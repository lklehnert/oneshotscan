use std::io::{self, IsTerminal, Write};

pub struct ScanProgress {
    worker: bool,
    terminal: bool,
    current: Option<u8>,
    line_open: bool,
}

impl ScanProgress {
    pub fn new(worker: bool) -> Self {
        Self {
            worker,
            terminal: !worker && io::stderr().is_terminal(),
            current: None,
            line_open: false,
        }
    }

    pub fn update(&mut self, step: ScanStep) {
        let (percent, detail) = step.status();
        if self.worker {
            // The parent reports completion only after publishing the output.
            if percent > 0 && percent < 100 {
                let mut stdout = io::stdout().lock();
                let _ = writeln!(stdout, "scan-progress:{percent}");
                let _ = stdout.flush();
            }
            return;
        }

        if !self.terminal || self.current.is_some_and(|current| current >= percent) {
            return;
        }

        self.current = Some(percent);
        let line = format!("Scan model {percent:>3}%  {detail}");
        let mut stderr = io::stderr().lock();
        let _ = write!(stderr, "\r{line:<51}");
        self.line_open = percent != 100;
        if !self.line_open {
            let _ = writeln!(stderr);
        }
        let _ = stderr.flush();
    }

    pub fn end_line(&mut self) {
        if self.line_open {
            let _ = writeln!(io::stderr().lock());
            self.line_open = false;
        }
    }

    #[cfg(feature = "embedded-cuda-worker")]
    pub fn relay(&mut self, message: &str) {
        let Some(percent) = message.strip_prefix("scan-progress:") else {
            return;
        };
        let Ok(percent) = percent.parse::<u8>() else {
            return;
        };

        let stages = [
            ScanStep::Load,
            ScanStep::Mask,
            ScanStep::Grid,
            ScanStep::Refine,
            ScanStep::Render,
            ScanStep::Relight,
        ];
        if let Some(step) = stages.into_iter().find(|step| step.status().0 == percent) {
            self.update(step);
        }
    }
}

impl Drop for ScanProgress {
    fn drop(&mut self) {
        self.end_line();
    }
}

#[derive(Clone, Copy)]
pub enum ScanStep {
    Start,
    Load,
    Mask,
    Grid,
    Refine,
    Render,
    Relight,
    Done,
}

impl ScanStep {
    fn status(self) -> (u8, &'static str) {
        match self {
            Self::Start => (0, "Opening photo"),
            Self::Load => (6, "Loading models"),
            Self::Mask => (18, "Locating paper"),
            Self::Grid => (35, "Estimating page geometry"),
            Self::Refine => (70, "Refining the grid"),
            Self::Render => (80, "Unwarping the photo"),
            Self::Relight => (90, "Correcting illumination"),
            Self::Done => (100, "Done"),
        }
    }
}
