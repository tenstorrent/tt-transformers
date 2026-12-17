# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Trace capture, replay, and persistent-resource ownership."""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import ttnn
from loguru import logger
from ttnn.tools import trace_allocation_tracker

from tt_transformers.llm_runtime.program_compiler import (
    ProgramCompiler,
    ProgramKey,
    signature_digest,
    validate_sha256_digest,
)
from tt_transformers.llm_runtime.tensor_resources import (
    TensorResourceOrphan,
    attach_cleanup_failures,
    best_effort_deallocate_owned_tensors,
    raise_cleanup_failures,
    release_orphans,
)

_TRACE_KEY_DOMAIN = "tttv2.llm-runtime.trace"
_TRACE_KEY_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class TraceKey:
    """Full content digest for one operation-produced trace signature."""

    digest: str

    def __post_init__(self) -> None:
        validate_sha256_digest(self.digest, "trace")

    @classmethod
    def from_signature(cls, signature: Any) -> TraceKey:
        return cls(signature_digest(_TRACE_KEY_DOMAIN, _TRACE_KEY_SCHEMA_VERSION, signature))


@dataclass
class PersistentInputs:
    """Trace-owned persistent replay inputs opaque to public runtime APIs."""

    values: Any


@dataclass(frozen=True)
class InputRefreshPolicy:
    every_replay: tuple[str, ...] = ()
    full_on_batch_reset: bool = True
    full_on_graph_switch: bool = True
    full_without_device_feedback: bool = True
    refresh_page_table_on_change: bool = True


@dataclass(frozen=True)
class RefreshDecision:
    full: bool
    page_table: bool
    fields: tuple[str, ...]


@dataclass
class TraceArtifact:
    trace_id: int
    persistent_inputs: PersistentInputs
    outputs: Any
    refresh_policy: InputRefreshPolicy
    trace_released: bool = False
    deallocated_tensor_ids: set[int] = field(default_factory=set, repr=False)


@dataclass(frozen=True)
class TraceBodyPlan:
    """A trace shared by every tail trace that names its signature.

    A tail is captured after its body and replayed straight after it, and
    reads the body's outputs, so those outputs live as long as the body.
    """

    signature: Any
    prepare_inputs: Callable[[], PersistentInputs | Any]
    capture: Callable[[PersistentInputs], Any]


@dataclass(frozen=True)
class TraceCapturePlan:
    """Operation-produced specification for one trace-capable compiled program.

    With a ``body``, this plan is a tail: ``prepare_inputs`` receives the
    body's persistent inputs and ``capture`` receives them and then the body's
    outputs.
    """

    program_key: ProgramKey
    trace_signature: Any
    operation: str
    prepare_inputs: Callable[..., PersistentInputs | Any]
    capture: Callable[..., Any]
    refresh_policy: InputRefreshPolicy = InputRefreshPolicy()
    schema_fingerprint: Any = None
    prepare_workspace: Callable[[], Any] | None = None
    workspace_fingerprint: Any = None
    prime: Callable[[PersistentInputs], Any] | None = None
    release_prime_output: Callable[[Any], list[BaseException]] | None = None
    prepare_capture: Callable[[PersistentInputs], None] | None = None
    prime_workspace: Callable[[PersistentInputs, Any], None] | None = None
    body: TraceBodyPlan | None = None

    def __post_init__(self) -> None:
        if self.operation not in ("prefill", "decode"):
            raise ValueError(f"Unsupported trace operation: {self.operation!r}")
        if (self.prime is None) is not (self.release_prime_output is None):
            raise ValueError("trace capture prime and output releaser must be configured together")
        if self.body is not None and not isinstance(self.body, TraceBodyPlan):
            raise TypeError("trace capture body must be a TraceBodyPlan")


@dataclass
class TraceRecord:
    signature: Any
    operation: str
    artifact: TraceArtifact | None = None


@dataclass
class TraceAliasRecord:
    """Program-local postprocess state kept outside the shared hidden trace."""

    trace_key: TraceKey
    workspace_fingerprint: Any
    prepare_workspace: Callable[[], Any] | None = field(default=None, repr=False)
    prime_workspace: Callable[[PersistentInputs, Any], None] | None = field(default=None, repr=False)
    workspace: Any = None
    deallocated_tensor_ids: set[int] = field(default_factory=set, repr=False)


class TraceCompiler:
    """Register, capture, replay, and release traces for compiled programs.

    ``TracedExecutor.compile_*`` first compiles an eager program and calls
    `register_capture_plan`. `WarmupCoordinator` calls
    `capture_all` only after the complete configured program set exists.
    Forward execution then calls `replay` with operation-owned refresh
    logic. The compiler owns trace artifacts and persistent inputs, while the
    composed ``ProgramCompiler`` remains the sole program registry.
    """

    def __init__(self, program_compiler: ProgramCompiler):
        if not isinstance(program_compiler, ProgramCompiler):
            raise TypeError("program_compiler must be a ProgramCompiler")
        self.program_compiler = program_compiler
        self.mesh_device = program_compiler.mesh_device
        self._traces: dict[TraceKey, TraceRecord] = {}
        self._plans: dict[TraceKey, TraceCapturePlan] = {}
        self._program_to_trace: dict[ProgramKey, TraceKey] = {}
        self._aliases: dict[ProgramKey, TraceAliasRecord] = {}
        # Bodies are kept apart from the program-facing traces: no program
        # replays a body on its own.
        self._bodies: dict[TraceKey, TraceRecord] = {}
        self._body_plans: dict[TraceKey, TraceBodyPlan] = {}
        self._body_for_trace: dict[TraceKey, TraceKey] = {}
        self._rollback_orphans: list[TensorResourceOrphan] = []
        self._capture_in_progress = False
        self._activated = False
        self._released = False
        # The last key replayed at each stage. Prefill traces and decode bodies
        # own resident inputs and share the "body" stage; "tail" is the decode
        # tail replayed with the last body, if any.
        self._previous_replay_keys: dict[str, TraceKey | None] = {"body": None, "tail": None}
        self._replay_count = 0
        self._replay_counts = {"prefill": 0, "decode": 0}
        self._device_program_cache_entries: tuple[int, ...] | None = None
        self._replay_failed = False
        # A decode body replayed alone by replay_body, waiting for replay_tail.
        self._pending_body: TraceKey | None = None

    # Public API

    @property
    def trace_active(self) -> bool:
        return self._activated

    @property
    def replay_count(self) -> int:
        """Return successfully submitted trace replays across all operations."""

        return self._replay_count

    @property
    def replay_counts(self) -> dict[str, int]:
        """Return a snapshot of successfully submitted replays by operation."""

        return dict(self._replay_counts)

    @property
    def trace_count(self) -> int:
        """Return the number of semantic hidden traces in the registry."""

        return len(self._traces)

    @property
    def previous_replay_keys(self) -> dict[str, TraceKey | None]:
        """Return the last key replayed at each stage: ``body`` and ``tail``."""

        return dict(self._previous_replay_keys)

    @property
    def body_count(self) -> int:
        """Return the number of shared bodies the registered tails replay after."""

        return len(self._bodies)

    @property
    def trace_association_count(self) -> int:
        """Return the number of compiled-program aliases associated to traces."""

        return len(self._program_to_trace)

    def registered_coverage(self, operation: str) -> tuple[tuple[TraceKey, Any], ...]:
        """Return registered trace keys/signatures for one operation."""

        if operation not in ("prefill", "decode"):
            raise ValueError(f"Unsupported trace operation: {operation!r}")
        return tuple(
            (trace_key, record.signature) for trace_key, record in self._traces.items() if record.operation == operation
        )

    def get(self, key: TraceKey) -> TraceRecord | None:
        """Return the record needed to finish an operation-specific replay."""

        return self._traces.get(key)

    def trace_key_for_program(self, program_key: ProgramKey) -> TraceKey | None:
        """Return the registered trace association for one compiled program."""

        return self._program_to_trace.get(program_key)

    def workspace_for_program(self, program_key: ProgramKey) -> Any:
        """Return one alias's postprocess workspace after capture allocation."""

        alias = self._aliases.get(program_key)
        if alias is None:
            raise RuntimeError(f"Program key {program_key.digest} has no trace alias workspace")
        return alias.workspace

    def register_capture_plan(self, plan: TraceCapturePlan) -> TraceKey:
        """Validate a compiled source and register one explicit trace association."""

        self._ensure_live()
        if self._capture_in_progress or self._activated:
            raise RuntimeError("Cannot register trace capture plans during capture or after trace activation")
        self.program_compiler.require_compiled(plan.program_key)

        trace_key = TraceKey.from_signature(plan.trace_signature)
        existing_association = self._program_to_trace.get(plan.program_key)
        if existing_association is not None and existing_association != trace_key:
            raise ValueError(f"Program key {plan.program_key.digest} already has a different trace association")
        existing_alias = self._aliases.get(plan.program_key)
        if existing_alias is not None and existing_alias.workspace_fingerprint != plan.workspace_fingerprint:
            raise ValueError(
                f"Program key {plan.program_key.digest} was registered with a different workspace fingerprint"
            )
        body_key = None if plan.body is None else TraceKey.from_signature(plan.body.signature)
        if body_key is not None and body_key in self._traces:
            raise RuntimeError(f"Trace key collision for digest {body_key.digest}: a body matches a trace")
        if trace_key in self._bodies:
            raise RuntimeError(f"Trace key collision for digest {trace_key.digest}: a trace matches a body")

        record = self._traces.get(trace_key)
        if record is None:
            record = TraceRecord(
                signature=plan.trace_signature,
                operation=plan.operation,
            )
            self._traces[trace_key] = record
            self._plans[trace_key] = plan
        else:
            if record.signature != plan.trace_signature:
                raise RuntimeError(f"Trace key collision for digest {trace_key.digest}: retained signature differs")
            if record.operation != plan.operation:
                raise RuntimeError(f"Trace key collision for digest {trace_key.digest}: operation differs")
            if self._plans[trace_key].refresh_policy != plan.refresh_policy:
                raise ValueError(f"Trace key {trace_key.digest} was registered with a different refresh policy")
            if self._plans[trace_key].schema_fingerprint != plan.schema_fingerprint:
                raise ValueError(f"Trace key {trace_key.digest} was registered with a different schema fingerprint")
            if self._body_for_trace.get(trace_key) != body_key:
                raise ValueError(f"Trace key {trace_key.digest} was registered with a different body")
        if body_key is not None:
            body = self._bodies.get(body_key)
            if body is None:
                self._bodies[body_key] = TraceRecord(signature=plan.body.signature, operation=plan.operation)
                self._body_plans[body_key] = plan.body
            elif body.signature != plan.body.signature or body.operation != plan.operation:
                raise RuntimeError(f"Trace key collision for digest {body_key.digest}: retained body differs")
            self._body_for_trace[trace_key] = body_key
        self._program_to_trace[plan.program_key] = trace_key
        if existing_alias is None:
            self._aliases[plan.program_key] = TraceAliasRecord(
                trace_key=trace_key,
                workspace_fingerprint=plan.workspace_fingerprint,
                prepare_workspace=plan.prepare_workspace,
                prime_workspace=plan.prime_workspace,
            )
        return trace_key

    def capture_all(self) -> None:
        """Allocate every persistent input before beginning the first capture."""

        self._ensure_live()
        if self._activated:
            return
        if self._capture_in_progress:
            raise RuntimeError("Trace capture is already in progress")
        if not self._plans:
            return
        if self.program_compiler.compile_orphan_count:
            raise RuntimeError("Cannot capture while unreleased compile outputs remain")

        prepared: dict[TraceKey, tuple[PersistentInputs, TraceCapturePlan]] = {}
        body_inputs: dict[TraceKey, PersistentInputs] = {}
        captured_keys: set[TraceKey] = set()
        captured_bodies: set[TraceKey] = set()
        self._capture_in_progress = True
        try:
            for trace_key, plan in self._plans.items():
                self.program_compiler.require_compiled(plan.program_key)
                body_key = self._body_for_trace.get(trace_key)
                if body_key is None:
                    values = plan.prepare_inputs()
                else:
                    if body_key not in body_inputs:
                        body_inputs[body_key] = _as_persistent(self._body_plans[body_key].prepare_inputs())
                    values = plan.prepare_inputs(body_inputs[body_key])
                prepared[trace_key] = (_as_persistent(values), plan)

            for program_key, alias in self._aliases.items():
                if alias.prepare_workspace is not None:
                    alias.workspace = alias.prepare_workspace()

            capture_order = sorted(
                prepared,
                key=lambda trace_key: self._traces[trace_key].operation == "prefill",
            )
            for trace_key in capture_order:
                persistent, plan = prepared[trace_key]
                # All exact bodies must run before any trace can retain addresses.
                if plan.prepare_capture is not None:
                    plan.prepare_capture(persistent)
                if plan.prime is not None:
                    prime_output = None
                    try:
                        prime_output = plan.prime(persistent)
                        ttnn.synchronize_device(self.mesh_device)
                    except BaseException as primary:
                        cleanup_failures = plan.release_prime_output(prime_output)
                        try:
                            ttnn.synchronize_device(self.mesh_device)
                        except BaseException as error:
                            cleanup_failures.append(error)
                        attach_cleanup_failures(primary, cleanup_failures)
                        raise
                    release_failures = plan.release_prime_output(prime_output)
                    try:
                        ttnn.synchronize_device(self.mesh_device)
                    except BaseException as error:
                        release_failures.append(error)
                    if release_failures:
                        raise_cleanup_failures(release_failures)
                    logger.info(f"Primed {plan.operation} trace capture body: signature={plan.trace_signature!r}")

            for alias in self._aliases.values():
                if alias.prime_workspace is not None:
                    persistent, _ = prepared[alias.trace_key]
                    alias.prime_workspace(persistent, alias.workspace)

            self._device_program_cache_entries = self.program_compiler.device_program_cache_entries()
            for trace_key in capture_order:
                persistent, plan = prepared[trace_key]
                body_key = self._body_for_trace.get(trace_key)
                body_outputs: tuple[Any, ...] = ()
                if body_key is not None:
                    body = self._bodies[body_key]
                    if body.artifact is None:
                        self._capture_record(
                            body,
                            body_inputs[body_key],
                            InputRefreshPolicy(),
                            lambda key=body_key: self._body_plans[key].capture(body_inputs[key]),
                            on_artifact=lambda key=body_key: captured_bodies.add(key),
                        )
                    body_artifact = body.artifact
                    if body_artifact is None:
                        raise RuntimeError(f"Trace body {body_key.digest} was not captured")
                    body_outputs = (body_artifact.outputs,)
                if plan.prepare_capture is not None:
                    plan.prepare_capture(persistent)
                self._capture_record(
                    self._traces[trace_key],
                    persistent,
                    plan.refresh_policy,
                    lambda plan=plan, persistent=persistent, body_outputs=body_outputs: plan.capture(
                        persistent, *body_outputs
                    ),
                    on_artifact=lambda key=trace_key: captured_keys.add(key),
                )

            ttnn.synchronize_device(self.mesh_device)
            self._capture_in_progress = False
            self.program_compiler.set_trace_capture_in_progress(False)
            self._activated = True
            self.program_compiler.set_trace_active(True)
            _trim_host_allocator()
        except BaseException as primary:
            cleanup_failures = self._release_trace_resources()
            cleanup_failures.extend(self._release_alias_workspaces())
            for trace_key, (persistent, _) in prepared.items():
                if trace_key in captured_keys:
                    continue
                orphan = TensorResourceOrphan(persistent.values)
                orphan_failures = best_effort_deallocate_owned_tensors(
                    orphan.values,
                    orphan.deallocated_tensor_ids,
                )
                cleanup_failures.extend(orphan_failures)
                if orphan_failures:
                    self._rollback_orphans.append(orphan)
            for body_key, persistent in body_inputs.items():
                if body_key in captured_bodies:
                    continue
                orphan = TensorResourceOrphan(persistent.values)
                orphan_failures = best_effort_deallocate_owned_tensors(
                    orphan.values,
                    orphan.deallocated_tensor_ids,
                )
                cleanup_failures.extend(orphan_failures)
                if orphan_failures:
                    self._rollback_orphans.append(orphan)

            self._activated = (
                bool(self._rollback_orphans)
                or any(record.artifact is not None for record in (*self._traces.values(), *self._bodies.values()))
                or any(alias.workspace is not None for alias in self._aliases.values())
            )
            self._capture_in_progress = False
            self.program_compiler.set_trace_capture_in_progress(False)
            self.program_compiler.set_trace_active(self._activated)
            attach_cleanup_failures(primary, cleanup_failures)
            raise

    def replay(
        self,
        program_key: ProgramKey,
        refresh_inputs: Callable[[TraceArtifact, RefreshDecision], None],
        *,
        reset_batch: bool = False,
        device_feedback_enabled: bool = False,
        feedback_compatible: bool = False,
        page_table_changed: bool = False,
        reload_inputs: bool | None = None,
        reload_page_table: bool = False,
        reload_sampling_params: bool = False,
    ) -> Any:
        """Refresh persistent inputs and enqueue one non-blocking trace replay."""

        self._ensure_live()
        if self._replay_failed:
            raise RuntimeError("Trace replay previously failed; clean up this executor before further execution")
        self._require_no_pending_body()
        self.program_compiler.require_compiled(program_key)
        trace_key = self._program_to_trace.get(program_key)
        if trace_key is None:
            raise RuntimeError(f"Program key {program_key.digest} has no trace association")
        record = self._traces[trace_key]
        artifact = record.artifact
        if artifact is None:
            raise RuntimeError(f"Trace key {trace_key.digest} has not been captured")

        body_key = self._body_for_trace.get(trace_key)
        body_artifact = None
        if body_key is not None:
            body_artifact = self._bodies[body_key].artifact
            if body_artifact is None:
                raise RuntimeError(f"Trace key {trace_key.digest} has no captured body")
        # Compare each stage with the same stage of the previous replay: a body
        # and its tail replay every step, so comparing with the last trace run
        # would see a switch each time. A tail switch is still a graph switch:
        # a tail that does not feed tokens back leaves its body's inputs stale.
        resident_key = trace_key if body_key is None else body_key

        policy = artifact.refresh_policy
        switched = self._previous_replay_keys["body"] != resident_key or (
            body_key is not None and self._previous_replay_keys["tail"] != trace_key
        )
        if reload_inputs is None:
            full = (
                (policy.full_on_batch_reset and reset_batch)
                or (policy.full_on_graph_switch and switched)
                or (policy.full_without_device_feedback and not (device_feedback_enabled and feedback_compatible))
            )
            decision = RefreshDecision(
                full=full,
                page_table=policy.refresh_page_table_on_change and page_table_changed,
                fields=policy.every_replay,
            )
        else:
            if reload_inputs and reload_page_table:
                raise ValueError("reload_inputs and reload_page_table are mutually exclusive")
            if not reload_inputs and (switched or not (device_feedback_enabled and feedback_compatible)):
                raise RuntimeError("Decode trace requires reload_inputs=True to establish resident inputs")
            decision = RefreshDecision(
                full=reload_inputs,
                page_table=reload_page_table,
                fields=("sampling",) if reload_sampling_params else (),
            )
        self._require_unchanged_program_cache("before replay")
        try:
            refresh_inputs(artifact, decision)
            self._require_unchanged_program_cache("while refreshing replay inputs")
            if body_artifact is not None:
                # Enqueue the tail directly after its body: the tail reads the
                # body's outputs, and another replay in between could overwrite
                # them.
                ttnn.execute_trace(self.mesh_device, body_artifact.trace_id, cq_id=0, blocking=False)
            ttnn.execute_trace(self.mesh_device, artifact.trace_id, cq_id=0, blocking=False)
        except BaseException:
            # Refresh can move slot state or advance RNG counters. Its partial
            # device work cannot be rolled back safely or repeated on retry.
            self._replay_failed = True
            raise
        self._replay_count += 1
        self._replay_counts[record.operation] += 1
        self._previous_replay_keys["body"] = resident_key
        self._previous_replay_keys["tail"] = trace_key if body_key is not None else None
        return artifact.outputs

    @property
    def body_pending(self) -> bool:
        """True between `replay_body` and its `replay_tail`."""

        return self._pending_body is not None

    def body_outputs(self, body_signature: Any) -> Any:
        """Return a captured decode body's retained outputs, or raise if it has none."""

        record = self._bodies.get(TraceKey.from_signature(body_signature))
        if record is None or record.artifact is None:
            raise RuntimeError("Required decode body trace is unavailable")
        return record.artifact.outputs

    def replay_body(
        self,
        body_signature: Any,
        refresh_inputs: Callable[[TraceArtifact, RefreshDecision], None],
        *,
        device_feedback_enabled: bool,
        feedback_compatible: bool,
        reload_inputs: bool,
        accepts_tail: Callable[[Any], bool],
        reload_page_table: bool = False,
    ) -> Any:
        """Refresh a decode body's inputs and enqueue its trace without a tail.

        Deferred device sampling runs the model body when the step is submitted
        and its sampling tail later, once the step's grammar mask exists. Until
        `replay_tail` runs, every other replay raises: the tail reads the body's
        retained outputs, and another replay in between could overwrite them.
        Returns the body's outputs.

        ``accepts_tail`` tells, from a tail's trace signature, whether that tail
        may sample this step. A failed tail is terminal, so the body runs only
        when a captured tail it accepts exists and, for a resident step, when
        the tail that fed its inputs back is one it accepts. Every tail of one
        body shares that body's inputs, so a resident step admitted here may be
        sampled by any of them: `replay_tail` does not check residency again.
        """

        self._ensure_live()
        if self._replay_failed:
            raise RuntimeError("Trace replay previously failed; clean up this executor before further execution")
        self._require_no_pending_body()
        body_key = TraceKey.from_signature(body_signature)
        record = self._bodies.get(body_key)
        if record is None or record.artifact is None:
            raise RuntimeError(f"Trace key {body_key.digest} has no captured body")
        if reload_inputs and reload_page_table:
            raise ValueError("reload_inputs and reload_page_table are mutually exclusive")
        tails = {
            trace_key
            for trace_key, tail_body in self._body_for_trace.items()
            if tail_body == body_key
            and self._traces[trace_key].artifact is not None
            and accepts_tail(self._traces[trace_key].signature)
        }
        if not tails:
            raise RuntimeError(f"Trace key {body_key.digest} has no captured tail that can sample this step")
        switched = self._previous_replay_keys["body"] != body_key or self._previous_replay_keys["tail"] not in tails
        if not reload_inputs and (switched or not (device_feedback_enabled and feedback_compatible)):
            raise RuntimeError("Decode trace requires reload_inputs=True to establish resident inputs")
        decision = RefreshDecision(full=reload_inputs, page_table=reload_page_table, fields=())
        artifact = record.artifact
        self._require_unchanged_program_cache("before replay")
        try:
            refresh_inputs(artifact, decision)
            self._require_unchanged_program_cache("while refreshing replay inputs")
            ttnn.execute_trace(self.mesh_device, artifact.trace_id, cq_id=0, blocking=False)
        except BaseException:
            self._replay_failed = True
            raise
        self._pending_body = body_key
        return artifact.outputs

    def replay_tail(
        self,
        program_key: ProgramKey,
        refresh_inputs: Callable[[TraceArtifact], None],
    ) -> Any:
        """Refresh a decode tail's sampling inputs and enqueue it after its pending body.

        The body already ran, so any failure here is terminal for this compiler.
        Whether the body could keep resident inputs was settled by `replay_body`
        before it ran; the tail refreshes only its own sampling inputs.
        """

        self._ensure_live()
        if self._replay_failed:
            raise RuntimeError("Trace replay previously failed; clean up this executor before further execution")
        body_key = self._pending_body
        if body_key is None:
            raise RuntimeError("No decode body is pending; replay_body must run first")
        try:
            self.program_compiler.require_compiled(program_key)
            trace_key = self._program_to_trace.get(program_key)
            if trace_key is None:
                raise RuntimeError(f"Program key {program_key.digest} has no trace association")
            artifact = self._traces[trace_key].artifact
            if artifact is None:
                raise RuntimeError(f"Trace key {trace_key.digest} has not been captured")
            if self._body_for_trace.get(trace_key) != body_key:
                raise RuntimeError("Decode tail does not follow the pending body")
            self._require_unchanged_program_cache("before replay")
            refresh_inputs(artifact)
            self._require_unchanged_program_cache("while refreshing replay inputs")
            ttnn.execute_trace(self.mesh_device, artifact.trace_id, cq_id=0, blocking=False)
        except BaseException:
            self._replay_failed = True
            raise
        self._pending_body = None
        record = self._traces[trace_key]
        self._replay_count += 1
        self._replay_counts[record.operation] += 1
        self._previous_replay_keys["body"] = body_key
        self._previous_replay_keys["tail"] = trace_key
        return artifact.outputs

    def cleanup(self) -> None:
        """Release traces and persistent inputs, then reopen the program gate."""

        if self._released:
            return
        failures = self._release_trace_resources()
        failures.extend(self._release_alias_workspaces())
        failures.extend(release_orphans(self._rollback_orphans))
        if failures:
            self._activated = True
            self.program_compiler.set_trace_active(True)
            error = RuntimeError(f"Failed to release {len(failures)} trace resource(s)")
            attach_cleanup_failures(error, failures)
            raise error from failures[0]
        self._capture_in_progress = False
        self._activated = False
        self._previous_replay_keys = {"body": None, "tail": None}
        self.program_compiler.set_trace_capture_in_progress(False)
        self.program_compiler.set_trace_active(False)
        self._released = True

    # Private implementation

    def _require_unchanged_program_cache(self, phase: str) -> None:
        self.program_compiler.require_unchanged_device_program_cache(self._device_program_cache_entries, phase=phase)

    def _release_trace_resources(self) -> list[BaseException]:
        failures: list[BaseException] = []
        for record in (*self._traces.values(), *self._bodies.values()):
            failures.extend(self._release_trace(record))
        return failures

    def _capture_record(
        self,
        record: TraceRecord,
        persistent: PersistentInputs,
        refresh_policy: InputRefreshPolicy,
        capture: Callable[[], Any],
        *,
        on_artifact: Callable[[], None],
    ) -> None:
        """Capture one trace into ``record``; ``on_artifact`` runs once it owns ``persistent``."""

        self._require_unchanged_program_cache("before capture")
        self.program_compiler.set_trace_capture_in_progress(True)
        trace_id = ttnn.begin_trace_capture(self.mesh_device, cq_id=0)
        outputs = None
        capture_ended = False
        try:
            outputs = capture()
            ttnn.end_trace_capture(self.mesh_device, trace_id, cq_id=0)
            capture_ended = True
            ttnn.synchronize_device(self.mesh_device)
            self._require_unchanged_program_cache("during capture")
        except BaseException as primary:
            # A capture that raised before ``end_trace_capture`` leaves the device
            # recording. Releasing the trace without closing the region first leaks it,
            # and every later capture records into it. Ported from
            # tenstorrent/tt-metal#55343.
            cleanup_failures = []
            if not capture_ended:
                try:
                    ttnn.end_trace_capture(self.mesh_device, trace_id, cq_id=0)
                except BaseException as error:
                    cleanup_failures.append(error)
            record.artifact = TraceArtifact(
                trace_id=trace_id,
                persistent_inputs=persistent,
                outputs=outputs,
                refresh_policy=refresh_policy,
            )
            on_artifact()
            cleanup_failures.extend(self._release_trace(record))
            attach_cleanup_failures(primary, cleanup_failures)
            raise
        record.artifact = TraceArtifact(
            trace_id=trace_id,
            persistent_inputs=persistent,
            outputs=outputs,
            refresh_policy=refresh_policy,
        )
        logger.info(f"Captured {record.operation} trace: signature={record.signature!r}")
        on_artifact()
        _acknowledge_trace_outputs(outputs)
        self.program_compiler.set_trace_capture_in_progress(False)

    def _release_alias_workspaces(self) -> list[BaseException]:
        failures: list[BaseException] = []
        for alias in self._aliases.values():
            if alias.workspace is None:
                continue
            alias_failures = best_effort_deallocate_owned_tensors(
                alias.workspace,
                alias.deallocated_tensor_ids,
            )
            failures.extend(alias_failures)
            if not alias_failures:
                alias.workspace = None
        return failures

    def _release_trace(self, record: TraceRecord) -> list[BaseException]:
        artifact = record.artifact
        if artifact is None:
            return []
        if not artifact.trace_released:
            try:
                ttnn.release_trace(self.mesh_device, artifact.trace_id)
            except BaseException as error:
                return [error]
            artifact.trace_released = True

        failures = best_effort_deallocate_owned_tensors(
            (artifact.persistent_inputs.values, artifact.outputs),
            artifact.deallocated_tensor_ids,
        )
        if failures:
            return failures
        record.artifact = None
        return []

    def _require_no_pending_body(self) -> None:
        if self._pending_body is not None:
            raise RuntimeError("A decode body is waiting for its sampling tail; no other trace may replay first")

    def _ensure_live(self) -> None:
        if self._released:
            raise RuntimeError("TraceCompiler has been released")


def _as_persistent(values: Any) -> PersistentInputs:
    return values if isinstance(values, PersistentInputs) else PersistentInputs(values)


def _trim_host_allocator() -> None:
    """Return released trace-capture staging arenas to the OS when supported."""

    try:
        malloc_trim = ctypes.CDLL(None).malloc_trim
    except (AttributeError, OSError):
        return
    malloc_trim.argtypes = (ctypes.c_size_t,)
    malloc_trim.restype = ctypes.c_int
    malloc_trim(0)


def _acknowledge_trace_outputs(value: Any) -> None:
    """Exempt only retained trace outputs, never implicit or cache allocations."""

    if isinstance(value, ttnn.Tensor):
        trace_allocation_tracker.acknowledge_corruptible(value)
    elif isinstance(value, dict):
        for nested in value.values():
            _acknowledge_trace_outputs(nested)
    elif isinstance(value, (tuple, list)):
        for nested in value:
            _acknowledge_trace_outputs(nested)
