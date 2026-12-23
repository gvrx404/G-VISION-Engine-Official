//! Timestamped horizontal Studio camera recordings for prediction evaluation.
use std::{
    fs::{File, OpenOptions},
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};

pub struct CameraRecording {
    writer: BufWriter<File>,
    path: PathBuf,
    started: Instant,
    last: Option<f64>,
    samples: usize,
}

impl CameraRecording {
    pub fn start(path: &Path) -> io::Result<Self> {
        let file = OpenOptions::new().write(true).create_new(true).open(path)?;
        let mut writer = BufWriter::new(file);
        writeln!(writer, "seconds,x,z")?;
        Ok(Self { writer, path: path.to_owned(), started: Instant::now(), last: None, samples: 0 })
    }

    pub fn sample(&mut self, x: f32, z: f32) -> io::Result<()> {
        if !x.is_finite() || !z.is_finite() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid camera position"));
        }
        let seconds = self.started.elapsed().as_secs_f64();
        if self.last.is_some_and(|last| seconds - last < 0.001) {
            return Ok(());
        }
        writeln!(self.writer, "{seconds:.9},{x},{z}")?;
        self.last = Some(seconds);
        self.samples += 1;
        if self.samples.is_multiple_of(60) {
            self.writer.flush()?;
        }
        Ok(())
    }

    pub fn finish(mut self) -> io::Result<PathBuf> {
        self.writer.flush()?;
        Ok(self.path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_csv_without_overwriting_existing_files() {
        let path = std::env::temp_dir().join(format!("gv-camera-{}.csv", uuid::Uuid::new_v4()));
        let mut recording = CameraRecording::start(&path).unwrap();
        assert!(CameraRecording::start(&path).is_err());
        recording.sample(2., 3.).unwrap();
        assert!(recording.sample(f32::NAN, 0.).is_err());
        recording.finish().unwrap();
        let contents = std::fs::read_to_string(&path).unwrap();
        assert!(contents.starts_with("seconds,x,z\n") || contents.starts_with("seconds,x,z\r\n"));
        assert!(contents.contains(",2,3"));
        std::fs::remove_file(path).unwrap();
    }
}
