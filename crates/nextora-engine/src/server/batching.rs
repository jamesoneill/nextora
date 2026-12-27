//! One bounded work queue per loaded model. Socket reads/writes, sampling and
//! lease accounting stay with the HTTP handler. No Rayon thread waits for a
//! second client, even with a single CPU worker.
use super::{RuntimeSequence, ServedModel, Step};
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, Weak, mpsc::{self, Receiver, SyncSender}},
    time::Duration,
};

const MAX_SLOTS: usize = 4;

pub(super) enum Operation {
    Prefill(Vec<u32>, usize),
    Decode(u32),
}

impl Operation {
    fn decode(&self) -> bool { matches!(self, Self::Decode(_)) }
}

#[derive(Default)]
pub(super) struct Stats {
    prefills: usize,
    steps: usize,
    grouped: usize,
    max_width: usize,
    retries: usize,
}

impl Stats {
    pub(super) fn report(&self, enabled: bool) -> Value {
        json!({"enabled": enabled, "prefill_turns": self.prefills, "decode_steps": self.steps,
            "batched_steps": self.grouped, "largest_decode_batch": self.max_width,
            "single_retries": self.retries})
    }
}

struct Row {
    state: RuntimeSequence,
    output: Step,
}

struct Job {
    row: Box<Row>,
    op: Operation,
    contested: bool,
    reply: SyncSender<(Box<Row>, Result<()>, usize, bool)>,
}

#[derive(Default)]
pub(super) struct Scheduler {
    channel: Mutex<Option<Arc<SyncSender<Job>>>>,
}

impl Scheduler {
    // Other requests may already have replaced the disconnected worker.
    // Clear only the sender that actually failed.
    fn retire(&self, failed: &Arc<SyncSender<Job>>) {
        let mut current = self.channel.lock().unwrap();
        if current.as_ref().is_some_and(|tx| Arc::ptr_eq(tx, failed)) {
            *current = None;
        }
    }

    pub(super) fn execute(
        &self, owner: &Arc<ServedModel>, pool: &Arc<rayon::ThreadPool>,
        state: &mut Option<RuntimeSequence>, output: &mut Step,
        op: Operation, contested: bool, stats: &mut Stats,
    ) -> Result<()> {
        let tx = {
            let mut current = self.channel.lock().unwrap();
            if current.is_none() {
                let (tx, rx) = mpsc::sync_channel(MAX_SLOTS);
                let weak = Arc::downgrade(owner);
                let workers = pool.clone();
                std::thread::Builder::new().name("nextora-decode".into())
                    .spawn(move || run(weak, workers, rx))?;
                *current = Some(Arc::new(tx));
            }
            current.as_ref().unwrap().clone()
        };
        let (reply, receiver) = mpsc::sync_channel(1);
        let row = Box::new(Row {
            state: state.take().context("generation state is absent")?,
            output: std::mem::take(output),
        });
        // A closed channel drops the row and leaves an empty lease. Drop must
        // never return a partially computed sequence to the idle pool.
        if tx.send(Job { row, op, contested, reply }).is_err() {
            self.retire(&tx);
            bail!("decode scheduler stopped");
        }
        let (row, result, width, retried) = receiver.recv()
            .inspect_err(|_| self.retire(&tx))
            .context("decode worker stopped")?;
        let Row { state: next, output: step } = *row;
        *state = Some(next);
        *output = step;
        result?;
        if width == 0 {
            stats.prefills += 1;
        } else {
            stats.steps += 1;
            stats.grouped += usize::from(width > 1);
            stats.max_width = stats.max_width.max(width);
            stats.retries += usize::from(retried);
        }
        Ok(())
    }
}

// Decode takes the first turn under contention. After a decode group, give
// the oldest waiting prompt exactly one chunk even if decode stays busy.
fn take_turn<T>(queue: &mut VecDeque<T>, last_decode: bool, decode: impl Fn(&T) -> bool) -> Vec<T> {
    let prompt = queue.iter().position(|job| !decode(job));
    if let Some(i) = prompt {
        if last_decode || queue.iter().all(|job| !decode(job)) {
            return vec![queue.remove(i).unwrap()];
        }
    }
    let mut batch = Vec::new();
    while let Some(i) = queue.iter().position(&decode) {
        batch.push(queue.remove(i).unwrap());
    }
    batch
}

fn run(owner: Weak<ServedModel>, pool: Arc<rayon::ThreadPool>, rx: Receiver<Job>) {
    let mut queue: VecDeque<Job> = VecDeque::new();
    let mut last_decode = false;
    loop {
        if queue.is_empty() {
            let Ok(first) = rx.recv() else { return };
            queue.push_back(first);
        }
        queue.extend(rx.try_iter());
        // Only wait to form a group if there is another admitted request.
        // A waiting prompt, a single client or two ready rows bypass the wait.
        if queue.len() == 1 && queue[0].op.decode() && queue[0].contested {
            if let Ok(job) = rx.recv_timeout(Duration::from_micros(200)) {
                queue.push_back(job);
                queue.extend(rx.try_iter());
            }
        }
        let mut jobs = take_turn(&mut queue, last_decode, |j| j.op.decode());
        last_decode = jobs[0].op.decode();
        let Some(loaded) = owner.upgrade() else { return };
        let model = &loaded.model;
        let width = if last_decode { jobs.len() } else { 0 };
        let grouped = width > 1 && pool.install(|| {
            let mut rows: Vec<_> = jobs.iter_mut().map(|job| {
                let Operation::Decode(token) = &job.op else { unreachable!() };
                let row = &mut *job.row;
                (&mut row.state, *token, &mut row.output)
            }).collect();
            model.decode_batch(&mut rows)
        }).is_ok();
        // On failure the model has rewound every lane. Isolate a bad request
        // by running each row singly and reporting its own Result.
        let results: Vec<_> = jobs.iter_mut().map(|job| {
            if grouped { return Ok(()); }
            let row = &mut *job.row;
            pool.install(|| match &job.op {
                Operation::Prefill(chunk, end) =>
                    model.prefill_chunk_into(&mut row.state, chunk, *end, &mut row.output),
                Operation::Decode(id) => model.step_into(&mut row.state, *id, &mut row.output),
            })
        }).collect();
        drop(loaded);
        let retried = width > 1 && !grouped;
        for (job, result) in jobs.into_iter().zip(results) {
            let _ = job.reply.send((job.row, result, if retried { 1 } else { width }, retried));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stale_disconnect_cannot_retire_a_replacement_worker() {
        let scheduler = Scheduler::default();
        let old = Arc::new(mpsc::sync_channel(1).0);
        let new = Arc::new(mpsc::sync_channel(1).0);
        *scheduler.channel.lock().unwrap() = Some(new.clone());
        scheduler.retire(&old);
        assert!(Arc::ptr_eq(scheduler.channel.lock().unwrap().as_ref().unwrap(), &new));
        scheduler.retire(&new);
        assert!(scheduler.channel.lock().unwrap().is_none());
    }

    #[test]
    fn decode_groups_turn_over_and_prompts_progress_in_order() {
        let mut q = VecDeque::from([1, -1, 2, -2]);
        let decode = |n: &i32| *n < 0;
        assert_eq!(take_turn(&mut q, false, decode), [-1, -2]);
        q.push_back(-3);
        assert_eq!(take_turn(&mut q, true, decode), [1]);
        q.push_back(3);
        assert_eq!(take_turn(&mut q, false, decode), [-3]);
        assert_eq!(take_turn(&mut q, true, decode), [2]);
        assert_eq!(take_turn(&mut q, false, decode), [3]);
        assert!(q.is_empty());
        q.extend([-1, -2, -3, -4]);
        assert_eq!(take_turn(&mut q, true, decode), [-1, -2, -3, -4]);
    }
}
