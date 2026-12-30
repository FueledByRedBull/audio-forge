//! The worker-backed processor against the inline one, on the stand-in
//! library of `fake`. The stand-in halves a frame, so every output value says
//! which input produced it: `0.5 * input` for a processed frame, the input of
//! the frame before it for a frame passed through dry (the model's one-frame
//! delay is kept), and 0 for the frame a reset leaves invalid.

use super::fake::{inline_processor, worker_processor, Fake};
use super::worker::{
    poll_interval, AdaptiveLadderState, AdaptiveLadderTier, DelayMatchedBypassRing, TestFault,
    ADAPTIVE_OVERRUN_TRIGGER_COUNT, ADAPTIVE_RECOVERY_FRAMES, IDLE_AFTER, IDLE_POLL_INTERVAL,
    WORKER_LATE_AFTER, WORKER_QUEUE_FRAMES, WORKER_TRANSIT_SAMPLES,
};
use super::*;
use std::time::{Duration, Instant};

const FRAME: usize = DEEPFILTER_FRAME_SIZE;
const LL: DeepFilterModel = DeepFilterModel::LowLatency;

fn wait_until(what: &str, mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !condition() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn drain(processor: &mut DeepFilterProcessor, output: &mut Vec<f32>) {
    let mut block = [0.0_f32; FRAME];
    while processor.available_samples() > 0 {
        let count = processor.pop_samples_into(&mut block);
        output.extend_from_slice(&block[..count]);
    }
}

/// Input value of frame `n` in the constant-frame tests.
fn level(n: usize) -> f32 {
    0.1 * (n + 1) as f32
}

fn push_level(processor: &mut DeepFilterProcessor, n: usize) {
    assert_eq!(processor.push_samples(&[level(n); FRAME]), FRAME);
    processor.process_frames();
}

/// Call `process_frames` until `frames` frames of output have come out.
fn collect_frames(processor: &mut DeepFilterProcessor, frames: usize) -> Vec<f32> {
    let mut output = Vec::new();
    wait_until("the output", || {
        processor.process_frames();
        drain(processor, &mut output);
        output.len() >= frames * FRAME
    });
    assert_eq!(output.len(), frames * FRAME);
    output
}

fn assert_frame(output: &[f32], n: usize, expected: f32) {
    let frame = &output[n * FRAME..(n + 1) * FRAME];
    assert!(
        frame.iter().all(|sample| *sample == expected),
        "frame {n} is {:?}, expected {expected}",
        &frame[..3]
    );
}

fn link(processor: &DeepFilterProcessor) -> &worker::WorkerLink {
    processor.link.as_ref().expect("a worker-backed processor")
}

/// Feed `input` in blocks of the given sizes and return everything that came
/// out. The worker answers each block before the next arrives, which keeps the
/// run independent of its speed; inline that wait is a no-op.
fn render(
    processor: &mut DeepFilterProcessor,
    fake: &Fake,
    input: &[f32],
    controls: &[GateControl],
    blocks: &[usize],
) -> Vec<f32> {
    let mut output = Vec::new();
    let mut pushed = 0;
    for &block in blocks.iter().cycle() {
        if pushed == input.len() {
            break;
        }
        let end = (pushed + block).min(input.len());
        assert_eq!(
            processor.push_controlled_samples(&input[pushed..end], &controls[pushed..end]),
            end - pushed
        );
        pushed = end;
        let fail_from = fake.fail_from.load(Ordering::Acquire) as usize;
        let succeeded = (pushed / FRAME).min(fail_from);
        // A block longer than the worker's queue is offered over several calls.
        wait_until("the worker", || {
            processor.process_frames();
            drain(processor, &mut output);
            processor.successful_inference_frames() as usize >= succeeded
                && started(fake) >= (pushed / FRAME).min(fail_from.saturating_add(1))
        });
        // Every pushed sample is out, or still pending.
        assert_eq!(
            pushed,
            output.len() + processor.available_samples() + processor.pending_input()
        );
    }
    let complete = pushed / FRAME * FRAME;
    wait_until("the last frames", || {
        processor.process_frames();
        drain(processor, &mut output);
        output.len() >= complete
    });
    assert_eq!(output.len(), complete);
    output
}

fn assert_same_bits(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "sample {index}: {actual} against {expected}"
        );
    }
}

#[test]
fn worker_output_is_bit_identical_to_the_inline_path() {
    // No tolerance: the worker runs the same code on the same frames in the
    // same order as the inline path, so the outputs match to the bit. Only the
    // time at which a frame comes out differs.
    let input: Vec<f32> = (0..FRAME * 37 + 123)
        .map(|i| (i as f32 * 0.031).sin() * 0.3 + (i as f32 * 0.0007).cos() * 0.1)
        .collect();
    let controls: Vec<GateControl> = (0..input.len())
        .map(|i| GateControl {
            gain: 0.02 + 0.98 * (0.5 + 0.5 * (i as f32 * 0.0011).sin()),
            open: (i / 700) % 3 != 0,
        })
        .collect();
    let blocks = [1000, 137, 480, 2500, 2];
    for model in [LL, DeepFilterModel::Standard] {
        for strength in [1.0, 0.37] {
            let (inline_fake, worker_fake) = (Fake::new(), Fake::new());
            let mut inline = inline_processor(&inline_fake, model, strength);
            let mut worker = worker_processor(&worker_fake, model, strength);
            let expected = render(&mut inline, &inline_fake, &input, &controls, &blocks);
            let actual = render(&mut worker, &worker_fake, &input, &controls, &blocks);

            assert_eq!(expected.len(), 37 * FRAME);
            assert_same_bits(&actual, &expected);
            assert!(actual.iter().any(|sample| *sample != 0.0));
            assert_eq!(worker.pending_input(), input.len() % FRAME);
            assert_eq!(worker.successful_inference_frames(), 37);
            assert!(!worker.backend_failed() && worker.backend_error().is_none());
            assert_eq!(worker.latency_samples(), inline.latency_samples());
            assert_eq!(link(&worker).owed_results(), 0);
        }
    }
}

#[test]
fn a_failing_frame_degrades_exactly_like_the_inline_path() {
    let input: Vec<f32> = (0..FRAME * 12)
        .map(|i| (i as f32 * 0.05).sin() * 0.2)
        .collect();
    let controls = vec![GateControl::BYPASS; input.len()];
    for fail_from in [0_u32, 2, 5] {
        let (inline_fake, worker_fake) = (Fake::new(), Fake::new());
        inline_fake.fail_from.store(fail_from, Ordering::Release);
        worker_fake.fail_from.store(fail_from, Ordering::Release);
        let mut inline = inline_processor(&inline_fake, LL, 0.5);
        let mut worker = worker_processor(&worker_fake, LL, 0.5);
        let expected = render(&mut inline, &inline_fake, &input, &controls, &[700]);
        let actual = render(&mut worker, &worker_fake, &input, &controls, &[700]);

        assert_same_bits(&actual, &expected);
        assert!(actual.iter().all(|sample| sample.is_finite()));
        for processor in [&inline, &worker] {
            assert!(processor.backend_failed() && !processor.is_ffi_available());
            assert_eq!(
                processor.backend_error(),
                Some("DeepFilterNet processing failed with non-finite SNR")
            );
            assert_eq!(processor.successful_inference_frames(), fail_from as u64);
            assert_eq!(processor.latency_samples(), 480);
        }
    }
}

#[test]
fn a_non_finite_frame_from_the_library_is_refused_like_the_inline_path() {
    let (inline_fake, worker_fake) = (Fake::new(), Fake::new());
    inline_fake.non_finite_from.store(3, Ordering::Release);
    worker_fake.non_finite_from.store(3, Ordering::Release);
    let mut inline = inline_processor(&inline_fake, LL, 1.0);
    let mut worker = worker_processor(&worker_fake, LL, 1.0);
    for n in 0..6 {
        push_level(&mut inline, n);
        push_level(&mut worker, n);
        let frames = n + 1;
        wait_until("the worker", || started(&worker_fake) >= frames.min(4));
    }
    let expected = collect_frames(&mut inline, 6);
    let actual = collect_frames(&mut worker, 6);

    assert_same_bits(&actual, &expected);
    assert!(actual.iter().all(|sample| sample.is_finite()));
    assert_eq!(
        worker.backend_error(),
        Some("DeepFilterNet processing produced non-finite output")
    );
    assert_eq!(worker.successful_inference_frames(), 3);
}

fn started(fake: &Fake) -> usize {
    fake.started.load(Ordering::Acquire) as usize
}

#[test]
fn a_worker_that_dies_or_panics_falls_back_to_dry_passthrough_and_says_why() {
    for (fault, reason) in [
        (TestFault::Panic, "DeepFilterNet worker panicked"),
        (TestFault::Exit, "DeepFilterNet worker stopped unexpectedly"),
    ] {
        let fake = Fake::new();
        let mut processor = worker_processor(&fake, LL, 1.0);
        for n in 0..2 {
            push_level(&mut processor, n);
            wait_until("the worker", || {
                processor.successful_inference_frames() as usize > n
            });
        }
        link(&processor).worker().inject_fault(fault);
        for n in 2..7 {
            push_level(&mut processor, n);
        }
        let output = collect_frames(&mut processor, 7);

        for n in 0..2 {
            assert_frame(&output, n, level(n) * 0.5);
        }
        for n in 2..7 {
            assert_frame(&output, n, level(n - 1));
        }
        assert!(processor.backend_failed() && !processor.is_ffi_available());
        assert_eq!(processor.backend_error(), Some(reason));
        assert_eq!(processor.successful_inference_frames(), 2);
        assert_eq!(processor.pending_input(), 0);
    }
}

#[test]
fn a_worker_that_stops_answering_is_declared_stalled_and_let_go() {
    let fake = Fake::new();
    fake.hold.store(true, Ordering::Release);
    let mut processor = worker_processor(&fake, LL, 1.0);
    let begun = Instant::now();
    for n in 0..14 {
        push_level(&mut processor, n);
    }
    assert!(
        begun.elapsed() < Duration::from_secs(2),
        "the calls waited for the stalled worker"
    );
    // Polled like the loop's idle passes do; the verdict takes 300 ms.
    let output = collect_frames(&mut processor, 14);

    assert!(processor.backend_failed() && !processor.is_ffi_available());
    assert_eq!(
        processor.backend_error(),
        Some("DeepFilterNet worker stopped answering")
    );
    assert!(output.iter().all(|sample| sample.is_finite()));
    // Nothing was lost: every frame is out as the dry input, one frame late.
    assert_frame(&output, 0, 0.0);
    for n in 1..14 {
        assert_frame(&output, n, level(n - 1));
    }
    assert_eq!(processor.pending_input(), 0);

    // The engine is still alive, but its worker was told to end: once the frame
    // it is stuck in returns, it frees the library state by itself.
    assert!(!fake.freed.load(Ordering::Acquire));
    fake.hold.store(false, Ordering::Release);
    wait_until("the declared-failed worker to end", || {
        fake.freed.load(Ordering::Acquire)
    });
}

#[test]
fn a_healthy_worker_frozen_with_the_loop_is_not_called_stalled() {
    // A capture gap leaves the loop 100 ms of backlog (10 frames), and a
    // machine-wide freeze stops the worker along with the loop. Neither says
    // anything against the worker, however long the freeze.
    let fake = Fake::new();
    fake.hold.store(true, Ordering::Release);
    let mut processor = worker_processor(&fake, LL, 1.0);
    for n in 0..10 {
        assert_eq!(processor.push_samples(&[level(n); FRAME]), FRAME);
    }
    processor.process_frames();
    wait_until("the worker to take a frame", || started(&fake) == 1);
    // One look at the silent worker before the freeze, so that the look after it
    // has a time to add.
    processor.process_frames();
    processor.process_frames();

    std::thread::sleep(Duration::from_millis(500));
    fake.hold.store(false, Ordering::Release);
    let output = collect_frames(&mut processor, 10);

    assert!(!processor.backend_failed() && processor.backend_error().is_none());
    for n in 0..10 {
        assert_frame(&output, n, level(n) * 0.5);
    }
}

#[test]
fn a_worker_slowed_by_a_stale_backlog_makes_the_frames_wait_and_loses_none() {
    // A reset leaves the results of three frames owed. They are discarded when
    // they arrive, and until then they take three of the worker's slots.
    let fake = Fake::new();
    fake.hold.store(true, Ordering::Release);
    let mut processor = worker_processor(&fake, LL, 1.0);
    for n in 0..3 {
        push_level(&mut processor, n);
    }
    processor.soft_reset();
    let frames = WORKER_QUEUE_FRAMES;
    for n in 0..frames {
        push_level(&mut processor, n);
    }
    // The last three frames wait for a slot; all of them are still pending, so
    // the time they spend waiting is in the published latency.
    assert_eq!(link(&processor).owed_results(), WORKER_QUEUE_FRAMES);
    assert_eq!(processor.pending_input(), frames * FRAME);
    assert_eq!(processor.available_samples(), 0);
    assert!(!processor.backend_failed() && processor.is_ffi_available());

    fake.hold.store(false, Ordering::Release);
    let output = collect_frames(&mut processor, frames);

    // The first frame after a reset is the model's invalid overlap.
    assert_frame(&output, 0, 0.0);
    for n in 1..frames {
        assert_frame(&output, n, level(n) * 0.5);
    }
    assert!(!processor.backend_failed());
    assert_eq!(processor.pending_input(), 0);
    assert_eq!(link(&processor).owed_results(), 0);
}

#[test]
fn a_whole_device_period_is_offered_in_one_pass() {
    // The largest period the opt-in fixed buffer allows: 8192 samples.
    let input: Vec<f32> = (0..8192).map(|i| (i as f32 * 0.037).sin() * 0.3).collect();
    let controls: Vec<GateControl> = (0..input.len())
        .map(|i| GateControl {
            gain: 0.02 + 0.98 * (0.5 + 0.5 * (i as f32 * 0.0013).sin()),
            open: (i / 600) % 3 != 0,
        })
        .collect();
    let frames = input.len() / FRAME;
    let (inline_fake, worker_fake) = (Fake::new(), Fake::new());
    let mut inline = inline_processor(&inline_fake, LL, 0.4);
    let mut worker = worker_processor(&worker_fake, LL, 0.4);
    let expected = render(&mut inline, &inline_fake, &input, &controls, &[input.len()]);

    assert_eq!(
        worker.push_controlled_samples(&input, &controls),
        input.len()
    );
    worker.process_frames();
    // Every complete frame went to the worker in this one call.
    assert_eq!(link(&worker).owed_results(), frames);
    assert_eq!(worker.pending_input(), input.len());
    let actual = collect_frames(&mut worker, frames);

    // The same audio, only later.
    assert_same_bits(&actual, &expected);
    assert_eq!(worker.successful_inference_frames(), frames as u64);
    assert!(!worker.backend_failed() && worker.backend_error().is_none());
    assert_eq!(worker.pending_input(), input.len() % FRAME);
}

#[test]
fn a_dead_worker_is_found_when_the_input_queue_overflows() {
    // The loop answers an overflow by resetting the queue, and large blocks
    // reach the overflow before they reach another `process_frames`, so the push
    // itself has to notice. Every look at the silent worker counts for 50 ms at
    // most, however long ago the last one was; the sleeps are longer than that,
    // so five looks make 250 ms and the push, the sixth, makes the 300.
    let fake = Fake::new();
    fake.hold.store(true, Ordering::Release);
    let mut processor = worker_processor(&fake, LL, 1.0);
    // 24 of the 26 frames the queue holds, then a block that does not fit.
    for n in 0..24 {
        assert_eq!(processor.push_samples(&[level(n); FRAME]), FRAME);
    }
    processor.process_frames();
    for _ in 0..6 {
        std::thread::sleep(Duration::from_millis(60));
        processor.process_frames();
    }
    assert!(!processor.backend_failed(), "250 ms are not 300");

    std::thread::sleep(Duration::from_millis(60));
    let accepted = processor.push_samples(&[0.1; 4 * FRAME]);
    assert!(accepted < 4 * FRAME, "the queue was meant to overflow");
    assert!(processor.backend_failed());
    assert_eq!(
        processor.backend_error(),
        Some("DeepFilterNet worker stopped answering")
    );

    // The caller's reset does not take the verdict back.
    processor.soft_reset();
    assert!(processor.backend_failed());
    push_level(&mut processor, 0);
    assert_eq!(collect_frames(&mut processor, 1).len(), FRAME);
    fake.hold.store(false, Ordering::Release);
}

#[test]
fn the_published_latency_is_the_models_plus_what_waits_for_a_frame_plus_the_transit() {
    // The formula the loop publishes, and the window the release health check
    // and the hardware validation accept for it: a bounded remainder on top of
    // the model and the worker's transit.
    for model in [LL, DeepFilterModel::Standard] {
        let fake = Fake::new();
        fake.hold.store(true, Ordering::Release);
        let mut worker = worker_processor(&fake, model, 1.0);
        // Nothing here is slow; the frames held at the worker are not late.
        worker
            .link
            .as_mut()
            .unwrap()
            .set_late_after(Duration::from_secs(3600));
        let mut inline = inline_processor(&Fake::new(), model, 1.0);
        let base = model.latency_samples();
        for remainder in [0_usize, 1, 100, 479] {
            // Frames in flight at the worker, offered together or alone, do not
            // move the figure while they are not late.
            for frames in [0_usize, 1, 3] {
                worker.soft_reset();
                inline.soft_reset();
                let samples = vec![0.1; frames * FRAME + remainder];
                worker.push_samples(&samples);
                worker.process_frames();
                inline.push_samples(&samples);
                inline.process_frames();
                let published = worker.reported_latency_samples();
                assert_eq!(published, base + remainder + WORKER_TRANSIT_SAMPLES);
                assert!(
                    (base + WORKER_TRANSIT_SAMPLES..base + WORKER_TRANSIT_SAMPLES + FRAME)
                        .contains(&published)
                );
                // Inline there is no transit and the frame is already answered.
                assert_eq!(inline.reported_latency_samples(), base + remainder);
                assert_eq!(worker.pending_input(), frames * FRAME + remainder);
            }
        }
        // Without a worker to wait for, the figure is the model's again.
        worker.soft_reset();
        worker.push_samples(&[0.1; 100]);
        worker.set_enabled(false);
        assert_eq!(worker.reported_latency_samples(), FRAME + 100);
        worker.set_enabled(true);
        fake.hold.store(false, Ordering::Release);
        link(&worker).worker().inject_fault(TestFault::Exit);
        wait_until("the worker to stop", || {
            link(&worker).worker().failure().is_some()
        });
        worker.process_frames();
        assert!(worker.backend_failed());
        assert_eq!(worker.reported_latency_samples(), base + 100);
    }
}

#[test]
fn the_loop_collects_on_idle_passes_only_while_the_worker_has_something_for_it() {
    let fake = Fake::new();
    fake.hold.store(true, Ordering::Release);
    let mut processor = worker_processor(&fake, LL, 1.0);
    assert!(!processor.has_pending_work());
    processor.push_samples(&[0.1; 100]);
    processor.process_frames();
    assert!(
        !processor.has_pending_work(),
        "a partial frame waits for input"
    );
    push_level(&mut processor, 0);
    assert!(processor.has_pending_work(), "a frame is at the worker");
    fake.hold.store(false, Ordering::Release);
    collect_frames(&mut processor, 1);
    wait_until("the answer to be taken", || {
        processor.process_frames();
        !processor.has_pending_work()
    });
    assert!(!inline_processor(&Fake::new(), LL, 1.0).has_pending_work());
}

/// Three frames are at the worker (it holds the first) when `interrupt` runs;
/// afterwards the worker answers them, and then a fresh stream is fed.
fn run_interruption(
    interrupt: impl FnOnce(&mut DeepFilterProcessor),
    pending_after: usize,
) -> Vec<f32> {
    let fake = Fake::new();
    fake.hold.store(true, Ordering::Release);
    let mut processor = worker_processor(&fake, LL, 1.0);
    for _ in 0..3 {
        assert_eq!(processor.push_samples(&[9.0; FRAME]), FRAME);
        processor.process_frames();
    }
    interrupt(&mut processor);
    assert_eq!(processor.pending_input(), pending_after);
    assert_eq!(processor.available_samples(), 0);
    fake.hold.store(false, Ordering::Release);
    wait_until("the stale frames", || {
        processor.successful_inference_frames() == 3
    });
    for n in 0..4 {
        push_level(&mut processor, n);
    }
    let output = collect_frames(&mut processor, 4 + pending_after / FRAME);
    assert_eq!(processor.pending_input(), 0);
    wait_until("the stale results to be dropped", || {
        processor.process_frames();
        link(&processor).owed_results() == 0
    });
    output
}

#[test]
fn a_reset_drops_the_frames_at_the_worker_and_their_results() {
    let output = run_interruption(|processor| processor.soft_reset(), 0);
    // The first frame after a reset is the model's invalid overlap; nothing of
    // the 9.0 frames the worker answered after the reset appears.
    assert_frame(&output, 0, 0.0);
    for n in 1..4 {
        assert_frame(&output, n, level(n) * 0.5);
    }
}

#[test]
fn disabling_and_enabling_never_replays_or_loses_a_frame() {
    // The frames stay queued across the toggle and are processed once, after
    // it; the answers the worker owed before it are dropped.
    let output = run_interruption(
        |processor| {
            processor.set_enabled(false);
            processor.set_enabled(true);
        },
        3 * FRAME,
    );
    assert_frame(&output, 0, 0.0);
    assert_frame(&output, 1, 9.0 * 0.5);
    assert_frame(&output, 2, 9.0 * 0.5);
    for n in 0..4 {
        assert_frame(&output, 3 + n, level(n) * 0.5);
    }
}

#[test]
fn the_dsp_side_of_worker_mode_does_not_allocate() {
    let fake = Fake::new();
    let mut processor = worker_processor(&fake, LL, 0.5);
    let block = [0.1_f32; 1000];
    let controls = [GateControl::BYPASS; 1000];
    let mut output = [0.0_f32; FRAME];
    let mut run = |processor: &mut DeepFilterProcessor, rounds: usize| {
        for _ in 0..rounds {
            processor.push_controlled_samples(&block, &controls);
            processor.process_frames();
            while processor.pop_samples_into(&mut output) > 0 {}
            processor.soft_reset();
        }
    };
    run(&mut processor, 5);

    // The rounds follow each other faster than the worker answers, so they
    // cover frames waiting for a slot and the abandoned results.
    crate::test_alloc::assert_no_allocations("worker mode, healthy", || run(&mut processor, 300));

    link(&processor).worker().inject_fault(TestFault::Exit);
    wait_until("the worker to stop", || {
        link(&processor).worker().failure().is_some()
    });
    crate::test_alloc::assert_no_allocations("worker mode, failed", || run(&mut processor, 50));
    assert!(processor.backend_failed());
}

#[test]
fn dropping_an_engine_whose_worker_is_in_a_slow_frame_returns_at_once() {
    let fake = Fake::new();
    fake.hold.store(true, Ordering::Release);
    let mut processor = worker_processor(&fake, LL, 1.0);
    push_level(&mut processor, 0);
    wait_until("the library to be entered", || started(&fake) == 1);

    // On another thread, so that a drop that waits fails the test instead of
    // hanging it.
    let (dropped, wait_for_drop) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        drop(processor);
        let _ = dropped.send(());
    });
    wait_for_drop
        .recv_timeout(Duration::from_secs(2))
        .expect("the drop waited for the worker's slow frame");
    // The frame is still being processed: the drop did not wait for it.
    assert!(!fake.freed.load(Ordering::Acquire));

    // Once the frame ends the worker stops and frees the library state.
    fake.hold.store(false, Ordering::Release);
    wait_until("the library state to be freed", || {
        fake.freed.load(Ordering::Acquire)
    });
}

#[test]
fn dropping_an_idle_worker_frees_the_library_state() {
    let fake = Fake::new();
    let mut processor = worker_processor(&fake, LL, 1.0);
    push_level(&mut processor, 0);
    drop(processor);
    wait_until("the library state to be freed", || {
        fake.freed.load(Ordering::Acquire)
    });
}

#[test]
fn a_retired_engine_ends_its_worker_before_it_is_dropped() {
    let fake = Fake::new();
    let mut engine = super::fake::worker_engine(&fake, LL, 1.0);
    engine.push_samples(&[0.1; FRAME]);
    engine.process_frames();
    engine.retire();
    wait_until("the library state to be freed", || {
        fake.freed.load(Ordering::Acquire)
    });
    drop(engine);
}

/// The real model, where the DeepFilter assets are enabled
/// (`AUDIOFORGE_ENABLE_DEEPFILTER`, `AUDIOFORGE_ALLOW_EXTERNAL_DF`,
/// `DEEPFILTER_MODEL_PATH`). The inline run uses the floating-point mode the
/// worker does, as the DSP loop did for the inline model; with that, the two
/// agree to the bit.
#[test]
fn the_real_model_gives_the_same_output_at_the_worker_as_inline() {
    const FRAMES: usize = 300;
    let mut seed = 0x2545_f491_u32;
    let input: Vec<f32> = (0..FRAMES * FRAME)
        .map(|i| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = (seed >> 8) as f32 / (1 << 24) as f32 - 0.5;
            let voice = (i as f32 * 0.043).sin() * (0.5 + 0.5 * (i as f32 * 0.0004).sin());
            0.2 * voice + 0.05 * noise
        })
        .collect();
    for model in [LL, DeepFilterModel::Standard] {
        let strength = || Arc::new(AtomicU32::new(0.8_f32.to_bits()));
        let mut inline = DeepFilterProcessor::new(strength(), model);
        if !inline.is_ffi_available() {
            eprintln!(
                "SKIPPED: the real {model:?} backend is unavailable: {:?}",
                inline.backend_error()
            );
            return;
        }
        let mut worker = DeepFilterProcessor::new(strength(), model).with_worker();
        assert!(worker.is_ffi_available(), "{:?}", worker.backend_error());

        let mut expected = Vec::new();
        // SAFETY: the same scoped floating-point mode the worker thread runs in,
        // with only stack-owned buffers.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let inline_time = unsafe {
            no_denormals::no_denormals(|| {
                let begun = Instant::now();
                for block in input.chunks(FRAME) {
                    inline.push_samples(block);
                    inline.process_frames();
                    drain(&mut inline, &mut expected);
                }
                begun.elapsed()
            })
        };

        let mut actual = Vec::new();
        for (index, block) in input.chunks(FRAME).enumerate() {
            worker.push_samples(block);
            worker.process_frames();
            wait_until("the worker", || {
                worker.successful_inference_frames() as usize > index
            });
            drain(&mut worker, &mut actual);
        }
        actual.extend(collect_frames(&mut worker, FRAMES - actual.len() / FRAME));

        eprintln!(
            "{model:?}: {:.2} ms per frame inline",
            inline_time.as_secs_f64() * 1000.0 / FRAMES as f64
        );
        assert_same_bits(&actual, &expected);
        assert!(actual.iter().any(|sample| *sample != 0.0));
        assert_eq!(worker.successful_inference_frames(), FRAMES as u64);
        assert!(!worker.backend_failed());
    }
}

#[test]
fn the_realtime_factory_puts_inference_at_a_worker_and_the_default_stays_inline() {
    use crate::dsp::noise_suppressor::{
        new_controlled_noise_suppression_engine, new_realtime_noise_suppression_engine, NoiseModel,
    };
    let strength = || Arc::new(AtomicU32::new(1.0_f32.to_bits()));
    let mut inline =
        new_controlled_noise_suppression_engine(NoiseModel::DeepFilterNetLL, strength());
    if !inline.backend_available() {
        eprintln!("SKIPPED: the real DeepFilterNet LL backend is unavailable");
        return;
    }
    let mut realtime =
        new_realtime_noise_suppression_engine(NoiseModel::DeepFilterNetLL, strength());
    assert!(realtime.backend_available());
    for engine in [&mut inline, &mut realtime] {
        engine.push_samples(&[0.1; FRAME]);
        engine.process_frames();
    }

    // The inline engine has answered by the time the call returns; the worker's
    // answer is collected by a later call.
    assert_eq!(inline.available_samples(), FRAME);
    assert_eq!(realtime.available_samples(), 0);
    wait_until("the worker's answer", || {
        realtime.process_frames();
        realtime.available_samples() == FRAME
    });
}

#[test]
fn frames_the_worker_is_late_with_are_counted_one_by_one() {
    let fake = Fake::new();
    fake.hold.store(true, Ordering::Release);
    let mut worker = worker_processor(&fake, LL, 1.0);
    worker
        .link
        .as_mut()
        .unwrap()
        .set_late_after(Duration::from_millis(20));
    let base = LL.latency_samples() + WORKER_TRANSIT_SAMPLES;
    assert_eq!(worker.reported_latency_samples(), base);
    assert_eq!(worker.push_samples(&[0.1; 3 * FRAME]), 3 * FRAME);
    worker.process_frames();
    assert_eq!(link(&worker).owed_results(), 3);

    std::thread::sleep(Duration::from_millis(60));
    // All three have waited longer than a frame: the latency is the nominal one
    // and the three frames that are late.
    assert_eq!(worker.reported_latency_samples(), base + 3 * FRAME);

    fake.hold.store(false, Ordering::Release);
    collect_frames(&mut worker, 3);
    wait_until("the answers to be taken", || {
        worker.process_frames();
        link(&worker).owed_results() == 0
    });
    let settled_transit = link(&worker).transit_samples();
    assert!(
        (48..=2_400).contains(&settled_transit),
        "transit EWMA out of bounds: {settled_transit}"
    );
    assert!(
        settled_transit > WORKER_TRANSIT_SAMPLES,
        "expected held frames (~60 ms) to raise transit EWMA above initial {WORKER_TRANSIT_SAMPLES}, got {settled_transit}"
    );
    assert_eq!(
        worker.reported_latency_samples(),
        LL.latency_samples() + settled_transit
    );
}

#[test]
fn a_worker_that_falls_behind_pushes_the_published_latency_out_of_the_tools_window() {
    // 30 ms a frame against a frame every 10 ms: the backlog grows. The window
    // the release health check and the hardware validation accept is
    // [base, base + 480) above the model's latency and the worker's transit.
    let fake = Fake::new();
    fake.delay_ms.store(30, Ordering::Release);
    let mut worker = worker_processor(&fake, LL, 1.0);
    let base = LL.latency_samples() + WORKER_TRANSIT_SAMPLES;
    let mut published = Vec::new();
    for n in 0..30 {
        push_level(&mut worker, n);
        std::thread::sleep(Duration::from_millis(10));
        published.push(worker.reported_latency_samples());
    }
    assert!(
        published.iter().any(|latency| *latency >= base + FRAME),
        "a backlog of {} frames went unreported: {published:?}",
        link(&worker).owed_results()
    );
    assert!(published.iter().all(|latency| *latency >= base));
    // The growth is visible, not a blip: the last readings are well past it.
    assert!(published[published.len() - 1] >= base + 3 * FRAME);
    assert!(link(&worker).owed_results() > 3);
    assert!(!worker.backend_failed());
}

#[test]
fn idle_worker_looks_less_often_but_answers_within_a_frame() {
    // Busy: every 500 us. Idle past `IDLE_AFTER`: less often, but never so
    // rarely that the first frame after a pause counts as late.
    assert_eq!(poll_interval(Duration::ZERO), Duration::from_micros(500));
    assert_eq!(
        poll_interval(IDLE_AFTER - Duration::from_millis(1)),
        Duration::from_micros(500)
    );
    assert_eq!(poll_interval(IDLE_AFTER), IDLE_POLL_INTERVAL);
    assert!(IDLE_POLL_INTERVAL > Duration::from_micros(500));
    // The worst measured model time (6.2 ms, LL) plus the longer wait stays
    // under the late threshold.
    assert!(IDLE_POLL_INTERVAL + Duration::from_micros(6_200) < WORKER_LATE_AFTER);
}

#[test]
fn a_frame_after_an_idle_stretch_puts_the_worker_back_on_the_busy_poll() {
    let fake = Fake::new();
    let mut processor = worker_processor(&fake, LL, 1.0);
    wait_until("the worker to go idle", || {
        link(&processor).worker().idle_polls() > 0
    });
    push_level(&mut processor, 0);
    wait_until("the frame to be answered", || {
        link(&processor).worker().inferred_frames() >= 1
    });
    // No frame can end the idle wait any more; from here the worker has just
    // had a frame and must not look at the idle interval again for IDLE_AFTER.
    let idle_polls = link(&processor).worker().idle_polls();
    std::thread::sleep(IDLE_AFTER / 5);
    assert_eq!(link(&processor).worker().idle_polls(), idle_polls);
}

#[cfg(target_os = "linux")]
#[test]
fn a_worker_counts_as_degraded_until_granted_and_never_after_it_ends() {
    static DEGRADED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let granted = super::worker::WorkerScheduling::pending(&DEGRADED);
    let refused = super::worker::WorkerScheduling::pending(&DEGRADED);
    let late = super::worker::WorkerScheduling::pending(&DEGRADED);
    assert_eq!(DEGRADED.load(Ordering::Relaxed), 3);

    super::worker::WorkerScheduling::answer(&granted.state, &DEGRADED, true);
    super::worker::WorkerScheduling::answer(&granted.state, &DEGRADED, true); // a repeat changes nothing
    super::worker::WorkerScheduling::answer(&refused.state, &DEGRADED, false);
    assert_eq!(DEGRADED.load(Ordering::Relaxed), 2);

    drop(granted);
    drop(refused);
    assert_eq!(DEGRADED.load(Ordering::Relaxed), 1);
    let late_state = std::sync::Arc::clone(&late.state);
    drop(late);
    assert_eq!(DEGRADED.load(Ordering::Relaxed), 0);
    // RTKit answers after the worker ended: nothing to give back.
    super::worker::WorkerScheduling::answer(&late_state, &DEGRADED, true);
    assert_eq!(DEGRADED.load(Ordering::Relaxed), 0);
}

#[test]
fn attenuation_limit_defaults_to_30_and_propagates_lock_free_inline_and_to_worker() {
    // Inline processor propagation & clamping.
    let inline_fake = Fake::new();
    let mut inline = inline_processor(&inline_fake, LL, 1.0);
    assert_eq!(inline.get_attenuation_limit_db(), 30.0);
    assert_eq!(
        f32::from_bits(inline_fake.atten_lim_bits.load(Ordering::Acquire)),
        30.0
    );

    inline.set_attenuation_limit_db(12.5);
    assert_eq!(inline.get_attenuation_limit_db(), 12.5);
    inline.push_samples(&[0.1; FRAME]);
    inline.process_frames();
    assert_eq!(
        f32::from_bits(inline_fake.atten_lim_bits.load(Ordering::Acquire)),
        12.5
    );

    inline.set_attenuation_limit_db(1.0);
    assert_eq!(inline.get_attenuation_limit_db(), 6.0);
    inline.set_attenuation_limit_db(99.0);
    assert_eq!(inline.get_attenuation_limit_db(), 30.0);
    inline.set_attenuation_limit_db(f32::NAN);
    assert_eq!(inline.get_attenuation_limit_db(), 30.0);

    // Worker processor live propagation without restarting worker.
    let worker_fake = Fake::new();
    let mut worker = worker_processor(&worker_fake, LL, 1.0);
    assert_eq!(worker.get_attenuation_limit_db(), 30.0);
    worker.set_attenuation_limit_db(15.0);
    assert_eq!(worker.get_attenuation_limit_db(), 15.0);
    push_level(&mut worker, 0);
    let _ = collect_frames(&mut worker, 1);
    assert_eq!(
        f32::from_bits(worker_fake.atten_lim_bits.load(Ordering::Acquire)),
        15.0
    );
    assert_eq!(worker_fake.created.load(Ordering::Acquire), 1);

    worker.set_attenuation_limit_db(9.0);
    push_level(&mut worker, 1);
    let _ = collect_frames(&mut worker, 1);
    assert_eq!(
        f32::from_bits(worker_fake.atten_lim_bits.load(Ordering::Acquire)),
        9.0
    );
    assert_eq!(worker_fake.created.load(Ordering::Acquire), 1);
}

#[test]
fn adaptive_ladder_tier_round_trips_u8() {
    assert_eq!(AdaptiveLadderTier::Standard.as_u8(), 0);
    assert_eq!(AdaptiveLadderTier::LowLatency.as_u8(), 1);
    assert_eq!(AdaptiveLadderTier::Bypass.as_u8(), 2);
    assert_eq!(AdaptiveLadderTier::from_u8(0), AdaptiveLadderTier::Standard);
    assert_eq!(
        AdaptiveLadderTier::from_u8(1),
        AdaptiveLadderTier::LowLatency
    );
    assert_eq!(AdaptiveLadderTier::from_u8(2), AdaptiveLadderTier::Bypass);
    assert_eq!(
        AdaptiveLadderTier::from_u8(255),
        AdaptiveLadderTier::Standard
    );
}

#[test]
fn adaptive_ladder_disabled_never_steps_down_and_resets_to_standard() {
    let mut ladder = AdaptiveLadderState::new();
    for _ in 0..50 {
        assert_eq!(
            ladder.record_frame(false, 15_000, true),
            AdaptiveLadderTier::Standard
        );
    }
    assert_eq!(ladder.stepdown_count(), 0);

    // Step down while enabled, then verify disabling immediately returns to Standard.
    for _ in 0..ADAPTIVE_OVERRUN_TRIGGER_COUNT {
        let _ = ladder.record_frame(true, 15_000, false);
    }
    assert_eq!(ladder.tier(), AdaptiveLadderTier::Bypass);
    assert_eq!(ladder.stepdown_count(), 1);
    assert_eq!(
        ladder.record_frame(false, 15_000, false),
        AdaptiveLadderTier::Standard
    );
    assert_eq!(ladder.ewma_us(), 0);
}

#[test]
fn adaptive_ladder_ignores_brief_spikes_without_flapping() {
    let mut ladder = AdaptiveLadderState::new();
    for _ in 0..20 {
        assert_eq!(
            ladder.record_frame(true, 1_000, false),
            AdaptiveLadderTier::Standard
        );
    }
    // Single 30 ms spike must not step down.
    assert_eq!(
        ladder.record_frame(true, 30_000, false),
        AdaptiveLadderTier::Standard
    );
    for _ in 0..20 {
        assert_eq!(
            ladder.record_frame(true, 1_000, false),
            AdaptiveLadderTier::Standard
        );
    }
    // Five consecutive 9 ms frames followed by normal frames must not step down.
    for _ in 0..5 {
        assert_eq!(
            ladder.record_frame(true, 9_000, false),
            AdaptiveLadderTier::Standard
        );
    }
    for _ in 0..20 {
        assert_eq!(
            ladder.record_frame(true, 1_000, false),
            AdaptiveLadderTier::Standard
        );
    }
    // 11 overruns (< 12) in a 20-frame window must not step down.
    for i in 0..20 {
        let dur = if i < ADAPTIVE_OVERRUN_TRIGGER_COUNT - 1 {
            9_000
        } else {
            1_000
        };
        assert_eq!(
            ladder.record_frame(true, dur, false),
            AdaptiveLadderTier::Standard
        );
    }
    assert_eq!(ladder.stepdown_count(), 0);
}

#[test]
fn adaptive_ladder_steps_down_on_sustained_ewma_or_window_overrun() {
    // 1. Sustained 8.0 ms frames (below 8.5 ms window threshold, above 7.5 ms EWMA).
    let mut ewma_ladder = AdaptiveLadderState::new();
    let mut stepped = false;
    for _ in 0..100 {
        if ewma_ladder.record_frame(true, 8_000, false) == AdaptiveLadderTier::Bypass {
            stepped = true;
            break;
        }
    }
    assert!(stepped, "sustained 8 ms frames must exceed 7.5 ms EWMA");
    assert_eq!(ewma_ladder.stepdown_count(), 1);

    // 2. 12 frames of 9.0 ms interleaved with 8 frames of 1.0 ms trigger window overrun.
    let mut win_ladder = AdaptiveLadderState::new();
    let mut triggered = false;
    for i in 0..20 {
        let dur = if i % 5 < 3 { 9_000 } else { 1_000 };
        if win_ladder.record_frame(true, dur, false) == AdaptiveLadderTier::Bypass {
            triggered = true;
            break;
        }
    }
    assert!(triggered, "12/20 overruns > 8.5 ms must trigger step-down");
    assert_eq!(win_ladder.stepdown_count(), 1);
}

#[test]
fn adaptive_ladder_two_tier_progression_and_hysteresis_recovery() {
    let mut ladder = AdaptiveLadderState::new();

    // Standard -> LowLatency when fallback LL is available.
    for _ in 0..ADAPTIVE_OVERRUN_TRIGGER_COUNT {
        let _ = ladder.record_frame(true, 10_000, true);
    }
    assert_eq!(ladder.tier(), AdaptiveLadderTier::LowLatency);
    assert_eq!(ladder.stepdown_count(), 1);

    // LowLatency -> Bypass on continued overrun.
    for _ in 0..ADAPTIVE_OVERRUN_TRIGGER_COUNT {
        let _ = ladder.record_frame(true, 10_000, true);
    }
    assert_eq!(ladder.tier(), AdaptiveLadderTier::Bypass);
    assert_eq!(ladder.stepdown_count(), 2);

    // Bypass stays latched for 499 cooldown frames and steps up to LowLatency on frame 500.
    for _ in 0..(ADAPTIVE_RECOVERY_FRAMES - 1) {
        assert_eq!(ladder.record_bypass_frame(true), AdaptiveLadderTier::Bypass);
    }
    assert_eq!(
        ladder.record_bypass_frame(true),
        AdaptiveLadderTier::LowLatency
    );

    // LowLatency recovers to Standard only after 500 frames with EWMA < 4.5 ms.
    for _ in 0..(ADAPTIVE_RECOVERY_FRAMES - 1) {
        assert_eq!(
            ladder.record_frame(true, 2_000, true),
            AdaptiveLadderTier::LowLatency
        );
    }
    assert_eq!(
        ladder.record_frame(true, 2_000, true),
        AdaptiveLadderTier::Standard
    );
    assert_eq!(ladder.stepdown_count(), 2);

    // Single-model Bypass recovers directly to Standard.
    ladder.force_bypass();
    assert_eq!(ladder.tier(), AdaptiveLadderTier::Bypass);
    assert_eq!(ladder.stepdown_count(), 3);
    ladder.enter_bypass_fallback();
    assert_eq!(ladder.stepdown_count(), 3);
    for _ in 0..(ADAPTIVE_RECOVERY_FRAMES - 1) {
        assert_eq!(
            ladder.record_bypass_frame(false),
            AdaptiveLadderTier::Bypass
        );
    }
    assert_eq!(
        ladder.record_bypass_frame(false),
        AdaptiveLadderTier::Standard
    );
}

#[test]
fn delay_matched_bypass_ring_preserves_exact_delay_and_sample_accounting() {
    let mut input = [0.0_f32; FRAME];
    let mut output = [0.0_f32; FRAME];
    for delay in 0..=3 {
        let mut ring = DelayMatchedBypassRing::new(delay);
        assert_eq!(ring.delay_frames(), delay);
        for n in 0..10 {
            input.fill(level(n));
            ring.process_frame(&input, &mut output);
            let expected = if n < delay { 0.0 } else { level(n - delay) };
            assert!(
                output.iter().all(|&s| s.to_bits() == expected.to_bits()),
                "delay={delay} frame={n}: got {}, expected {expected}",
                output[0]
            );
        }
        ring.reset();
        input.fill(level(0));
        ring.process_frame(&input, &mut output);
        let expected_after_reset = if delay == 0 { level(0) } else { 0.0 };
        assert!(output
            .iter()
            .all(|&s| s.to_bits() == expected_after_reset.to_bits()));
    }
}

#[test]
fn worker_voice_hold_and_adaptive_ladder_defaults_and_controls() {
    let fake = Fake::new();
    let mut worker = worker_processor(&fake, LL, 1.0);
    let w = link(&worker);
    assert!(!w.voice_hold_enabled());
    assert_eq!(w.voice_hold_restore_count(), 0);
    assert!(!w.adaptive_ladder_enabled());
    assert_eq!(w.adaptive_ladder_tier(), AdaptiveLadderTier::Standard);
    assert_eq!(w.adaptive_stepdown_count(), 0);

    w.set_voice_hold_enabled(true);
    assert!(w.voice_hold_enabled());
    w.set_speech_active_hint(true);
    w.set_speech_active_hint(false);
    w.set_voice_hold_enabled(false);
    assert!(!w.voice_hold_enabled());

    assert!(w.set_adaptive_fallback_ll_path(PathBuf::from("nonexistent-ll.afdf")));
    assert!(!w.set_adaptive_fallback_ll_path(PathBuf::from("second-ll.afdf")));

    push_level(&mut worker, 0);
    let output = collect_frames(&mut worker, 1);
    assert_frame(&output, 0, level(0) * 0.5);
    assert_eq!(
        link(&worker).adaptive_ladder_tier(),
        AdaptiveLadderTier::Standard
    );
    assert_eq!(link(&worker).adaptive_stepdown_count(), 0);
    assert!(link(&worker).last_inference_us() < 1_000_000);
}

#[test]
fn worker_adaptive_ladder_bypass_preserves_exact_sample_count() {
    let fake = Fake::new();
    fake.delay_ms.store(12, Ordering::Release);
    let mut worker = worker_processor(&fake, LL, 1.0);
    link(&worker).set_adaptive_ladder_enabled(true);
    assert!(link(&worker).adaptive_ladder_enabled());

    // Push enough frames to exceed the overrun window / EWMA threshold.
    let total_frames = 25usize;
    for n in 0..total_frames {
        push_level(&mut worker, n);
    }
    let output = collect_frames(&mut worker, total_frames);
    assert_eq!(output.len(), total_frames * FRAME);
    assert_eq!(
        link(&worker).adaptive_ladder_tier(),
        AdaptiveLadderTier::Bypass
    );
    assert!(link(&worker).adaptive_stepdown_count() >= 1);
    // Final frame in Bypass must match the 1-frame-delayed dry input.
    assert_frame(&output, total_frames - 1, level(total_frames - 2));
    assert!(!worker.backend_failed());
}
