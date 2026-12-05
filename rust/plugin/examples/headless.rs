//! Headless end-to-end check of the file protocol: runs the plugin's worker (no DAW), lets an outside process
//! (the Python MCP tools) fill the test bin, then loads/saves like the GUI would and renders audio.
//!   MCPSYNTH_DATA=/tmp/x cargo run -p mcpsynth-plugin --example headless -- <seconds>
use mcpsynth_plugin::{protocol, spawn_headless_worker, stop_worker};
use std::time::Duration;

fn main() {
    let secs: u64 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(8);
    let (shared, mut rx, h) = spawn_headless_worker(48000.0);
    std::thread::sleep(Duration::from_millis(500));
    let id = shared.persist.read().unwrap().instance_id.clone();
    println!("READY name={:?} id={}", shared.persist.read().unwrap().instance_name, id);

    let mut synth = mcpsynth_core::Synth::new(48000.0, 32);
    let mut done = false;
    for _ in 0..(secs * 10) {
        std::thread::sleep(Duration::from_millis(100));
        while let Ok(p) = rx.pop() {
            println!("COMPILED {:?} unsupported={:?}", p.name(), p.unsupported);
            synth.set_patch(p);
        }
        let snap = shared.snapshot.lock().unwrap().clone();
        if !done && snap.test.len() >= 2 {
            done = true;
            println!("TEST_BIN {:?}", snap.test.iter().map(|e| e.name.clone()).collect::<Vec<_>>());
            // GUI: click the second test preset
            let e = &snap.test[1];
            let json = std::fs::read_to_string(protocol::test_dir(&id).join(&e.file)).unwrap();
            {
                let mut p = shared.persist.write().unwrap();
                p.patch_json = json;
                p.loaded = protocol::Loaded { name: e.name.clone(), source: "test".into(), file: e.file.clone() };
            }
            std::thread::sleep(Duration::from_millis(300));
            while let Ok(p) = rx.pop() {
                println!("COMPILED {:?} unsupported={:?}", p.name(), p.unsupported);
                synth.set_patch(p);
            }
            synth.note_on(60, 0.9);
            let (mut l, mut r) = (vec![0.0f32; 24000], vec![0.0f32; 24000]);
            synth.process(&mut l, &mut r);
            let rms = (l.iter().map(|x| x * x).sum::<f32>() / l.len() as f32).sqrt();
            println!("AUDIO rms={rms:.4}");
            // GUI: save it, reject the first
            let saved = protocol::save_to_library(&id, &e.file, &e.name).unwrap();
            protocol::reject(&id, &snap.test[0].file).unwrap();
            shared.persist.write().unwrap().loaded = protocol::Loaded { name: e.name.clone(), source: "library".into(), file: saved.clone() };
            shared.dirty.store(true, std::sync::atomic::Ordering::Relaxed);
            println!("SAVED {saved}");
        }
    }
    stop_worker(&shared);
    h.join().unwrap();
}
