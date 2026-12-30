use std::error::Error;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::vision::Frame;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct Region {
    pub left: i32,
    pub top: i32,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RegionsConfig {
    pub player_health: Region,
    pub opponent_health: Region,
    pub play_area: Region,
}

impl RegionsConfig {
    pub fn from_json_str(s: &str) -> Result<Self, Box<dyn Error>> {
        let cfg: Self = serde_json::from_str(s)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_file(path: &Path) -> Result<Self, Box<dyn Error>> {
        let raw = fs::read_to_string(path)?;
        Self::from_json_str(&raw)
    }

    fn validate(&self) -> Result<(), Box<dyn Error>> {
        for (name, r) in [
            ("player_health", self.player_health),
            ("opponent_health", self.opponent_health),
            ("play_area", self.play_area),
        ] {
            if r.width == 0 || r.height == 0 {
                return Err(format!(
                    "region '{name}' has invalid zero dimension ({}x{})",
                    r.width, r.height
                )
                .into());
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct CapturedFrames {
    pub player_health: Frame,
    pub opponent_health: Frame,
    pub play_area: Frame,
}

pub trait FrameCapture {
    fn grab_all(&mut self) -> Result<CapturedFrames, Box<dyn Error>>;
}

/// Ensure physical pixel coordinates match between screen capture and calibration on Windows.
pub fn enable_dpi_awareness() {
    #[cfg(windows)]
    {
        use windows::Win32::UI::HiDpi::{SetProcessDpiAwareness, PROCESS_PER_MONITOR_DPI_AWARE};
        let _ = unsafe { SetProcessDpiAwareness(PROCESS_PER_MONITOR_DPI_AWARE) };
    }
}

pub struct Win32RegionCapture {
    config: RegionsConfig,
}

impl Win32RegionCapture {
    pub fn new(config: RegionsConfig) -> Self {
        Self { config }
    }

    #[cfg(windows)]
    fn grab_region(region: Region) -> Result<Frame, Box<dyn Error>> {
        use std::ffi::c_void;
        use std::mem::size_of;
        use windows::Win32::Graphics::Gdi::{
            BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject, GetDC,
            GetDIBits, ReleaseDC, SelectObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB,
            DIB_RGB_COLORS, SRCCOPY,
        };

        let w = region.width as i32;
        let h = region.height as i32;
        let mut bgra = vec![0u8; (region.width as usize) * (region.height as usize) * 4];

        unsafe {
            let screen_dc = GetDC(None);
            if screen_dc.is_invalid() {
                return Err("GetDC(None) failed".into());
            }
            let mem_dc = CreateCompatibleDC(screen_dc);
            if mem_dc.is_invalid() {
                let _ = ReleaseDC(None, screen_dc);
                return Err("CreateCompatibleDC failed".into());
            }
            let hbm = CreateCompatibleBitmap(screen_dc, w, h);
            if hbm.is_invalid() {
                let _ = DeleteDC(mem_dc);
                let _ = ReleaseDC(None, screen_dc);
                return Err("CreateCompatibleBitmap failed".into());
            }

            let old_obj = SelectObject(mem_dc, hbm);
            let blt_res = BitBlt(
                mem_dc,
                0,
                0,
                w,
                h,
                screen_dc,
                region.left,
                region.top,
                SRCCOPY,
            );

            let mut dib_ok = false;
            if blt_res.is_ok() {
                let mut bmi = BITMAPINFO {
                    bmiHeader: BITMAPINFOHEADER {
                        biSize: size_of::<BITMAPINFOHEADER>() as u32,
                        biWidth: w,
                        biHeight: -h, // top-down DIB
                        biPlanes: 1,
                        biBitCount: 32,
                        biCompression: BI_RGB.0,
                        ..Default::default()
                    },
                    ..Default::default()
                };
                let lines = GetDIBits(
                    mem_dc,
                    hbm,
                    0,
                    region.height,
                    Some(bgra.as_mut_ptr() as *mut c_void),
                    &mut bmi,
                    DIB_RGB_COLORS,
                );
                dib_ok = lines > 0;
            }

            let _ = SelectObject(mem_dc, old_obj);
            let _ = DeleteObject(hbm);
            let _ = DeleteDC(mem_dc);
            let _ = ReleaseDC(None, screen_dc);

            blt_res?;
            if !dib_ok {
                return Err("GetDIBits returned 0 scanlines".into());
            }
        }

        Ok(Frame::new(
            region.width as usize,
            region.height as usize,
            bgra,
        ))
    }

    #[cfg(not(windows))]
    fn grab_region(_region: Region) -> Result<Frame, Box<dyn Error>> {
        Err("Win32RegionCapture is only supported on Windows".into())
    }
}

impl FrameCapture for Win32RegionCapture {
    fn grab_all(&mut self) -> Result<CapturedFrames, Box<dyn Error>> {
        Ok(CapturedFrames {
            player_health: Self::grab_region(self.config.player_health)?,
            opponent_health: Self::grab_region(self.config.opponent_health)?,
            play_area: Self::grab_region(self.config.play_area)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_regions_config_parses_valid_json_and_rejects_invalid() {
        let valid = r#"{
            "player_health": {"left": 100, "top": 40, "width": 500, "height": 20},
            "opponent_health": {"left": 1300, "top": 40, "width": 500, "height": 20},
            "play_area": {"left": 200, "top": 200, "width": 1500, "height": 700}
        }"#;
        let cfg = RegionsConfig::from_json_str(valid).unwrap();
        assert_eq!(cfg.player_health.width, 500);
        assert_eq!(cfg.opponent_health.left, 1300);
        assert_eq!(cfg.play_area.height, 700);

        let missing_key = r#"{
            "player_health": {"left": 100, "top": 40, "width": 500, "height": 20}
        }"#;
        assert!(RegionsConfig::from_json_str(missing_key).is_err());

        let zero_dim = r#"{
            "player_health": {"left": 100, "top": 40, "width": 0, "height": 20},
            "opponent_health": {"left": 1300, "top": 40, "width": 500, "height": 20},
            "play_area": {"left": 200, "top": 200, "width": 1500, "height": 700}
        }"#;
        assert!(RegionsConfig::from_json_str(zero_dim).is_err());
    }
}
