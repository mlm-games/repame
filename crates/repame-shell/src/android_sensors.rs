use std::ffi::CString;
use std::os::raw::c_int;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use repose_core::input::SensorSample;
use repose_platform::sensor::{SensorBackend, SensorReading};

#[link(name = "android")]
unsafe extern "C" {}

const IDENT: c_int = 7;
const RATE_US: i32 = 20_000;
const RAD_TO_DEG: f32 = 180.0 / std::f32::consts::PI;
const MS2_TO_G: f32 = 1.0 / 9.806_65;

#[derive(Default)]
struct Latest {
    gyro: Option<[f32; 3]>,
    accel: Option<[f32; 3]>,
    seq: u64,
}

pub struct AndroidSensorBackend {
    device: String,
    latest: Arc<Mutex<Latest>>,
    seen: u64,
    running: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

pub fn backend() -> Option<(AndroidSensorBackend, String)> {
    let package = process_name()?;
    let running = Arc::new(AtomicBool::new(true));
    let latest = Arc::new(Mutex::new(Latest::default()));
    let worker_latest = latest.clone();
    let worker_running = running.clone();
    let worker_package = package.clone();
    let thread = std::thread::spawn(move || run(worker_package, worker_latest, worker_running));
    Some((
        AndroidSensorBackend {
            device: package.clone(),
            latest,
            seen: 0,
            running,
            thread: Some(thread),
        },
        package,
    ))
}

impl SensorBackend for AndroidSensorBackend {
    fn poll_sensors(&mut self) -> Vec<SensorReading> {
        let guard = self.latest.lock().unwrap();
        if guard.seq == self.seen {
            return Vec::new();
        }
        self.seen = guard.seq;
        let mut readings = Vec::new();
        if let Some(gyro) = guard.gyro {
            readings.push(SensorReading {
                device: self.device.clone(),
                sample: SensorSample::gyroscope(
                    gyro[0] * RAD_TO_DEG,
                    gyro[1] * RAD_TO_DEG,
                    gyro[2] * RAD_TO_DEG,
                ),
            });
        }
        if let Some(accel) = guard.accel {
            readings.push(SensorReading {
                device: self.device.clone(),
                sample: SensorSample::accelerometer(
                    accel[0] * MS2_TO_G,
                    accel[1] * MS2_TO_G,
                    accel[2] * MS2_TO_G,
                ),
            });
        }
        readings
    }
}

impl Drop for AndroidSensorBackend {
    fn drop(&mut self) {
        self.running.store(false, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn process_name() -> Option<String> {
    let cmdline = std::fs::read("/proc/self/cmdline").ok()?;
    let end = cmdline.iter().position(|&byte| byte == 0)?;
    let name = String::from_utf8_lossy(&cmdline[..end]).into_owned();
    (!name.is_empty()).then_some(name)
}

fn run(package: String, latest: Arc<Mutex<Latest>>, running: Arc<AtomicBool>) {
    let Ok(c_package) = CString::new(package) else {
        return;
    };
    let looper =
        unsafe { ndk_sys::ALooper_prepare(ndk_sys::ALOOPER_PREPARE_ALLOW_NON_CALLBACKS as c_int) };
    if looper.is_null() {
        return;
    }
    let manager = unsafe { ndk_sys::ASensorManager_getInstanceForPackage(c_package.as_ptr()) };
    if manager.is_null() {
        return;
    }
    let queue = unsafe {
        ndk_sys::ASensorManager_createEventQueue(manager, looper, IDENT, None, null_mut())
    };
    if queue.is_null() {
        return;
    }
    for sensor_type in [
        ndk_sys::ASENSOR_TYPE_GYROSCOPE,
        ndk_sys::ASENSOR_TYPE_ACCELEROMETER,
    ] {
        let sensor =
            unsafe { ndk_sys::ASensorManager_getDefaultSensor(manager, sensor_type as c_int) };
        if sensor.is_null() {
            continue;
        }
        unsafe {
            ndk_sys::ASensorEventQueue_enableSensor(queue, sensor);
            ndk_sys::ASensorEventQueue_setEventRate(queue, sensor, RATE_US);
        }
    }

    let mut events: [ndk_sys::ASensorEvent; 16] = unsafe { std::mem::zeroed() };
    while running.load(Ordering::Relaxed) {
        let ident = unsafe { ndk_sys::ALooper_pollOnce(100, null_mut(), null_mut(), null_mut()) };
        if ident != IDENT {
            continue;
        }
        let count = unsafe {
            ndk_sys::ASensorEventQueue_getEvents(queue, events.as_mut_ptr(), events.len())
        };
        if count <= 0 {
            continue;
        }
        let mut guard = latest.lock().unwrap();
        for event in &events[..count as usize] {
            let data = unsafe { event.__bindgen_anon_1.__bindgen_anon_1.data };
            let value = [data[0], data[1], data[2]];
            if event.type_ == ndk_sys::ASENSOR_TYPE_GYROSCOPE as c_int {
                guard.gyro = Some(value);
            } else if event.type_ == ndk_sys::ASENSOR_TYPE_ACCELEROMETER as c_int {
                guard.accel = Some(value);
            } else {
                continue;
            }
            guard.seq = guard.seq.wrapping_add(1);
        }
    }
    unsafe {
        ndk_sys::ASensorManager_destroyEventQueue(manager, queue);
    }
}
