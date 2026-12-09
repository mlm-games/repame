//! cpal output stream for a game that mixes its own audio.
//!
//! The stream owns only the device: the game renders each block by the
//! callback, so a core that already runs its own mixer keeps its own
//! threading instead of handing samples to a foreign one.

use cpal::SampleFormat;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

/// A live F32 output stream. Dropping it stops the callback.
pub struct AudioOutput {
    stream: cpal::Stream,
    sample_rate: u32,
    channels: u16,
}

impl AudioOutput {
    /// Opens the default output device at the closest rate the device offers to
    /// `sample_rate`, with interleaved F32 `channels`. `fill` is called on the
    /// audio thread with one block of interleaved samples and must write every
    /// sample, since silence is audible.
    pub fn new(
        channels: u16,
        sample_rate: u32,
        mut fill: impl FnMut(&mut [f32]) + Send + 'static,
    ) -> anyhow::Result<Self> {
        let device = cpal::default_host()
            .default_output_device()
            .ok_or_else(|| anyhow::anyhow!("no audio output device"))?;

        let options: Vec<_> = device.supported_output_configs()?.collect();
        // Some hosts (Android's AAudio) report one range per discrete rate rather
        // than a continuous span, so the range has to contain the requested rate
        // itself; taking the first match gives whichever rate comes first in the
        // list, and clamping to it fails or plays back at the wrong pitch.
        let range = options
            .iter()
            .find(|c| {
                c.sample_format() == SampleFormat::F32
                    && c.channels() >= channels
                    && c.min_sample_rate() <= sample_rate
                    && sample_rate <= c.max_sample_rate()
            })
            .or_else(|| {
                options
                    .iter()
                    .find(|c| c.sample_format() == SampleFormat::F32 && c.channels() >= channels)
            })
            .cloned();
        let picked = match range {
            Some(r) => {
                let (min_hz, max_hz) = (r.min_sample_rate(), r.max_sample_rate());
                let rate = if min_hz <= sample_rate && sample_rate <= max_hz {
                    sample_rate
                } else if min_hz > sample_rate {
                    min_hz
                } else {
                    max_hz
                };
                r.with_sample_rate(rate)
            }
            None => device.default_output_config()?,
        };

        let requested = channels.max(1);
        let actual_channels = picked.channels();
        let rate = picked.sample_rate();
        if rate != sample_rate {
            log::warn!(
                "audio: device runs at {} Hz, core expects {} Hz",
                rate,
                sample_rate
            );
        }
        if actual_channels != requested {
            log::warn!(
                "audio: device has {} channels, core wants {}",
                actual_channels,
                requested
            );
        }

        // A default block is ~10 ms at 48 kHz. Three of them gives the callback
        // room to be late without the device underrunning, for ~30 ms of latency.
        let config = cpal::StreamConfig {
            buffer_size: cpal::BufferSize::Fixed(actual_channels.max(1) as u32 * 1440),
            ..picked.config()
        };
        let err_fn = |e| log::error!("audio stream error: {e}");
        let stream = match picked.sample_format() {
            SampleFormat::F32 => device.build_output_stream(
                config,
                move |data: &mut [f32], _| fill(data),
                err_fn,
                None,
            )?,
            other => {
                return Err(anyhow::anyhow!(
                    "audio device does not offer F32 output, found {other:?}"
                ));
            }
        };
        stream.play()?;
        Ok(Self {
            stream,
            sample_rate: rate,
            channels: actual_channels,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn channels(&self) -> u16 {
        self.channels
    }

    /// Stops the device. A paused stream produces silence and keeps its thread.
    pub fn pause(&self) {
        if let Err(e) = self.stream.pause() {
            log::warn!("audio pause failed: {e}");
        }
    }

    pub fn resume(&self) {
        if let Err(e) = self.stream.play() {
            log::warn!("audio resume failed: {e}");
        }
    }
}
