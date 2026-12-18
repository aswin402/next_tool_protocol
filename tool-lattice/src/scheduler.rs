//! Iteration 6b: Lock-Partitioned Concurrency Scheduler.
//!
//! Unifies concurrency insights from Claude Code (`isConcurrencySafe`),
//! OpenAI Codex (`RwLock` read/write lock partitioning), Crush (bounded worker
//! semaphore), and Pi (optional one-way sequential batch escalation):
//! - Contiguous concurrency-safe read-only calls execute in parallel under a shared read lock.
//! - Mutating calls acquire an exclusive write lock and execute strictly serially.
//! - Results are always returned in deterministic original emission order.

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};
#[cfg(not(target_arch = "wasm32"))]
use std::thread;
use std::time::Duration;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use std::time::Instant;

use crate::error::Result;
use crate::types::{JsonValue, ToolDescriptor};

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
struct MonotonicTimer(Instant);

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
impl MonotonicTimer {
    fn start() -> Self {
        Self(Instant::now())
    }
    fn elapsed(&self) -> Duration {
        self.0.elapsed()
    }
}

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
struct MonotonicTimer;

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
impl MonotonicTimer {
    fn start() -> Self {
        Self
    }
    fn elapsed(&self) -> Duration {
        Duration::ZERO
    }
}

#[derive(Debug, Clone)]
pub struct ToolCallRequest {
    pub call_id: String,
    pub tool_id: String,
    pub args: BTreeMap<String, JsonValue>,
}

#[derive(Debug, Clone)]
pub struct ToolCallOutcome {
    pub call_id: String,
    pub tool_id: String,
    pub result: Result<JsonValue>,
    pub elapsed: Duration,
    pub executed_in_parallel_batch: bool,
}

#[derive(Debug, Clone)]
pub struct BatchReport {
    pub outcomes: Vec<ToolCallOutcome>,
    pub wall_clock: Duration,
    pub sum_individual: Duration,
    pub parallel_batches: usize,
    pub serial_steps: usize,
}

impl BatchReport {
    pub fn speedup(&self) -> f64 {
        let wall = self.wall_clock.as_secs_f64();
        if wall <= 1e-9 {
            1.0
        } else {
            self.sum_individual.as_secs_f64() / wall
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SchedulerConfig {
    /// Bounded worker parallelism cap (Crush semaphore discipline).
    pub max_parallelism: usize,
    /// When true, mirrors Pi's conservative one-way sequential batch escalation:
    /// if ANY tool in the batch is non-concurrency-safe, run the entire batch serially.
    pub strict_batch_escalation: bool,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_parallelism: 4,
            strict_batch_escalation: false,
        }
    }
}

/// Lock-partitioned tool execution scheduler.
pub struct ToolScheduler {
    pub config: SchedulerConfig,
    workspace_lock: Arc<RwLock<()>>,
}

impl Default for ToolScheduler {
    fn default() -> Self {
        Self::new(SchedulerConfig::default())
    }
}

impl ToolScheduler {
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            config,
            workspace_lock: Arc::new(RwLock::new(())),
        }
    }

    /// Executes a batch of tool calls while respecting `concurrency_safe` metadata
    /// and preserving deterministic output ordering.
    pub fn execute_batch<H>(
        &self,
        calls: &[ToolCallRequest],
        descriptors: &BTreeMap<String, ToolDescriptor>,
        handler: Arc<H>,
    ) -> BatchReport
    where
        H: Fn(&ToolCallRequest) -> Result<JsonValue> + Send + Sync + 'static,
    {
        let start_wall = MonotonicTimer::start();
        let mut outcomes: Vec<ToolCallOutcome> = Vec::with_capacity(calls.len());
        let mut parallel_batches = 0usize;
        let mut serial_steps = 0usize;

        let all_parallel_safe = calls.iter().all(|c| {
            descriptors
                .get(&c.tool_id)
                .map(|d| d.annotations.concurrency_safe)
                .unwrap_or(false)
        });

        // Pi conservative mode: any sequential tool escalates entire batch to serial.
        if self.config.strict_batch_escalation && !all_parallel_safe {
            for req in calls {
                let outcome = self.run_serial_exclusive(req, &handler);
                serial_steps += 1;
                outcomes.push(outcome);
            }
            let sum_individual = outcomes.iter().map(|o| o.elapsed).sum();
            return BatchReport {
                outcomes,
                wall_clock: start_wall.elapsed(),
                sum_individual,
                parallel_batches,
                serial_steps,
            };
        }

        // Codex/Claude Code lock-partitioned mode: group contiguous concurrency-safe
        // calls into bounded parallel chunks; run mutating calls exclusively in order.
        let mut i = 0usize;
        while i < calls.len() {
            let is_safe = descriptors
                .get(&calls[i].tool_id)
                .map(|d| d.annotations.concurrency_safe)
                .unwrap_or(false);

            if !is_safe {
                let outcome = self.run_serial_exclusive(&calls[i], &handler);
                serial_steps += 1;
                outcomes.push(outcome);
                i += 1;
                continue;
            }

            let batch_start = i;
            while i < calls.len() {
                let next_safe = descriptors
                    .get(&calls[i].tool_id)
                    .map(|d| d.annotations.concurrency_safe)
                    .unwrap_or(false);
                if !next_safe {
                    break;
                }
                i += 1;
            }

            let slice = &calls[batch_start..i];
            if slice.len() == 1 || self.config.max_parallelism <= 1 {
                let outcome = self.run_read_single(&slice[0], &handler, false);
                serial_steps += 1;
                outcomes.push(outcome);
            } else {
                parallel_batches += 1;
                let max_p = self.config.max_parallelism.max(1);
                for chunk in slice.chunks(max_p) {
                    let chunk_outcomes = self.run_parallel_chunk(chunk, &handler);
                    outcomes.extend(chunk_outcomes);
                }
            }
        }

        let sum_individual = outcomes.iter().map(|o| o.elapsed).sum();
        BatchReport {
            outcomes,
            wall_clock: start_wall.elapsed(),
            sum_individual,
            parallel_batches,
            serial_steps,
        }
    }

    fn run_serial_exclusive<H>(
        &self,
        req: &ToolCallRequest,
        handler: &Arc<H>,
    ) -> ToolCallOutcome
    where
        H: Fn(&ToolCallRequest) -> Result<JsonValue>,
    {
        let t0 = MonotonicTimer::start();
        let _guard = self
            .workspace_lock
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let result = handler(req);
        ToolCallOutcome {
            call_id: req.call_id.clone(),
            tool_id: req.tool_id.clone(),
            result,
            elapsed: t0.elapsed(),
            executed_in_parallel_batch: false,
        }
    }

    fn run_read_single<H>(
        &self,
        req: &ToolCallRequest,
        handler: &Arc<H>,
        in_parallel: bool,
    ) -> ToolCallOutcome
    where
        H: Fn(&ToolCallRequest) -> Result<JsonValue>,
    {
        let t0 = MonotonicTimer::start();
        let _guard = self
            .workspace_lock
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let result = handler(req);
        ToolCallOutcome {
            call_id: req.call_id.clone(),
            tool_id: req.tool_id.clone(),
            result,
            elapsed: t0.elapsed(),
            executed_in_parallel_batch: in_parallel,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn run_parallel_chunk<H>(
        &self,
        chunk: &[ToolCallRequest],
        handler: &Arc<H>,
    ) -> Vec<ToolCallOutcome>
    where
        H: Fn(&ToolCallRequest) -> Result<JsonValue> + Send + Sync + 'static,
    {
        let mut handles = Vec::with_capacity(chunk.len());
        for req in chunk {
            let req_owned = req.clone();
            let h = Arc::clone(handler);
            let lock = Arc::clone(&self.workspace_lock);
            let join = thread::spawn(move || {
                let t0 = MonotonicTimer::start();
                let _guard = lock
                    .read()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let result = h(&req_owned);
                ToolCallOutcome {
                    call_id: req_owned.call_id,
                    tool_id: req_owned.tool_id,
                    result,
                    elapsed: t0.elapsed(),
                    executed_in_parallel_batch: true,
                }
            });
            handles.push(join);
        }

        let mut out = Vec::with_capacity(chunk.len());
        for (idx, jh) in handles.into_iter().enumerate() {
            match jh.join() {
                Ok(outcome) => out.push(outcome),
                Err(_) => out.push(ToolCallOutcome {
                    call_id: chunk[idx].call_id.clone(),
                    tool_id: chunk[idx].tool_id.clone(),
                    result: Err(crate::error::LatticeError::ExecutionFailed {
                        tool_id: chunk[idx].tool_id.clone(),
                        message: "worker thread panicked during tool execution".to_string(),
                    }),
                    elapsed: Duration::from_millis(0),
                    executed_in_parallel_batch: true,
                }),
            }
        }
        out
    }

    /// Single-threaded deterministic fallback for `wasm32` targets.
    #[cfg(target_arch = "wasm32")]
    fn run_parallel_chunk<H>(
        &self,
        chunk: &[ToolCallRequest],
        handler: &Arc<H>,
    ) -> Vec<ToolCallOutcome>
    where
        H: Fn(&ToolCallRequest) -> Result<JsonValue> + Send + Sync + 'static,
    {
        chunk
            .iter()
            .map(|req| self.run_read_single(req, handler, true))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ToolAnnotations, ToolSource};

    #[test]
    fn parallel_reads_run_concurrently_while_writes_serialize() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let mut descs = BTreeMap::new();
        descs.insert(
            "fs.read".to_string(),
            ToolDescriptor::new(
                "fs",
                "read",
                "1.0.0",
                "Read file",
                vec![],
                "Str",
                ToolAnnotations::read_only_local(),
                ToolSource::Native,
            ),
        );
        descs.insert(
            "fs.edit".to_string(),
            ToolDescriptor::new(
                "fs",
                "edit",
                "1.0.0",
                "Edit file",
                vec![],
                "Ok",
                ToolAnnotations::mutating_local(),
                ToolSource::Native,
            ),
        );

        let calls = vec![
            ToolCallRequest {
                call_id: "c1".to_string(),
                tool_id: "fs.read".to_string(),
                args: BTreeMap::new(),
            },
            ToolCallRequest {
                call_id: "c2".to_string(),
                tool_id: "fs.read".to_string(),
                args: BTreeMap::new(),
            },
            ToolCallRequest {
                call_id: "c3".to_string(),
                tool_id: "fs.read".to_string(),
                args: BTreeMap::new(),
            },
            ToolCallRequest {
                call_id: "c4".to_string(),
                tool_id: "fs.edit".to_string(),
                args: BTreeMap::new(),
            },
        ];

        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_read_concurrency = Arc::new(AtomicUsize::new(0));
        let write_was_exclusive = Arc::new(AtomicBool::new(true));

        let in_flight_c = Arc::clone(&in_flight);
        let max_rc = Arc::clone(&max_read_concurrency);
        let write_excl = Arc::clone(&write_was_exclusive);

        let scheduler = ToolScheduler::default();
        let report = scheduler.execute_batch(
            &calls,
            &descs,
            Arc::new(move |req: &ToolCallRequest| {
                let active = in_flight_c.fetch_add(1, Ordering::SeqCst) + 1;
                if req.tool_id == "fs.read" {
                    max_rc.fetch_max(active, Ordering::SeqCst);
                } else if active != 1 {
                    write_excl.store(false, Ordering::SeqCst);
                }
                thread::sleep(Duration::from_millis(35));
                in_flight_c.fetch_sub(1, Ordering::SeqCst);
                Ok(JsonValue::Str(req.call_id.clone()))
            }),
        );

        assert_eq!(report.outcomes.len(), 4);
        assert_eq!(report.parallel_batches, 1);
        assert_eq!(report.serial_steps, 1);
        assert!(report.outcomes[0].executed_in_parallel_batch);
        assert!(!report.outcomes[3].executed_in_parallel_batch);
        assert!(
            max_read_concurrency.load(Ordering::SeqCst) >= 2,
            "expected >=2 reads running concurrently"
        );
        assert!(
            write_was_exclusive.load(Ordering::SeqCst),
            "mutating write tool must run exclusively"
        );
        assert!(
            report.speedup() > 1.2,
            "expected parallel speedup >1.2x, got {:.2}x",
            report.speedup()
        );
    }
}
