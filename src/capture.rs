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

    pub fn to_file(&self, path: &Path) -> Result<(), Box<dyn Error>> {
        self.validate()?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let json = serde_json::to_string_pretty(self)?;
        fs::write(path, json)?;
        Ok(())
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureBackend {
    /// Prefer DXGI Desktop Duplication on Windows; fall back automatically to Win32 GDI BitBlt.
    Auto,
    /// Require DXGI Desktop Duplication (low-latency GPU surface capture).
    Dxgi,
    /// Use Win32 GDI `BitBlt` region capture.
    Gdi,
}

pub trait FrameCapture {
    fn grab_all(&mut self) -> Result<CapturedFrames, Box<dyn Error>>;
    fn backend_name(&self) -> &'static str {
        "custom"
    }
}

/// Crop a `Region` from a full-desktop BGRA buffer whose top-left pixel is at `(origin_x, origin_y)`.
pub fn crop_bgra_region(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    origin_x: i32,
    origin_y: i32,
    region: Region,
) -> Result<Frame, Box<dyn Error>> {
    let rw = region.width as usize;
    let rh = region.height as usize;
    if rw == 0 || rh == 0 {
        return Err("cannot crop zero-sized region".into());
    }
    let rel_x = region.left - origin_x;
    let rel_y = region.top - origin_y;
    if rel_x < 0 || rel_y < 0 {
        return Err(format!(
            "region ({}, {}) lies outside capture origin ({}, {})",
            region.left, region.top, origin_x, origin_y
        )
        .into());
    }
    let x0 = rel_x as usize;
    let y0 = rel_y as usize;
    if x0 + rw > src_w || y0 + rh > src_h {
        return Err(format!(
            "region {}x{} at ({x0}, {y0}) exceeds desktop surface {src_w}x{src_h}",
            rw, rh
        )
        .into());
    }
    let needed = src_w.saturating_mul(src_h).saturating_mul(4);
    if src.len() < needed {
        return Err("source BGRA buffer shorter than declared dimensions".into());
    }

    let mut out = vec![0u8; rw * rh * 4];
    let row_bytes = rw * 4;
    for y in 0..rh {
        let src_off = ((y0 + y) * src_w + x0) * 4;
        let dst_off = y * row_bytes;
        out[dst_off..dst_off + row_bytes].copy_from_slice(&src[src_off..src_off + row_bytes]);
    }
    Ok(Frame::new(rw, rh, out))
}

/// Capture a single full-desktop BGRA snapshot (`(frame, origin_x, origin_y)`) using GDI.
/// Useful for in-app visual ROI calibration without external Python tools.
pub fn grab_desktop_snapshot() -> Result<(Frame, i32, i32), Box<dyn Error>> {
    #[cfg(windows)]
    {
        use windows::Win32::UI::WindowsAndMessaging::{GetSystemMetrics, SM_CXSCREEN, SM_CYSCREEN};
        let w = unsafe { GetSystemMetrics(SM_CXSCREEN) };
        let h = unsafe { GetSystemMetrics(SM_CYSCREEN) };
        if w <= 0 || h <= 0 {
            return Err("GetSystemMetrics returned invalid primary screen dimensions".into());
        }
        let region = Region {
            left: 0,
            top: 0,
            width: w as u32,
            height: h as u32,
        };
        let frame = Win32RegionCapture::grab_region(region)?;
        Ok((frame, 0, 0))
    }
    #[cfg(not(windows))]
    {
        Err("grab_desktop_snapshot is only supported on Windows".into())
    }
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

    fn backend_name(&self) -> &'static str {
        "Win32 GDI BitBlt"
    }
}

#[cfg(windows)]
struct DxgiState {
    device: windows::Win32::Graphics::Direct3D11::ID3D11Device,
    context: windows::Win32::Graphics::Direct3D11::ID3D11DeviceContext,
    duplication: windows::Win32::Graphics::Dxgi::IDXGIOutputDuplication,
    staging: Option<windows::Win32::Graphics::Direct3D11::ID3D11Texture2D>,
    staging_dims: (u32, u32),
    origin_x: i32,
    origin_y: i32,
    width: usize,
    height: usize,
    cached_bgra: Vec<u8>,
    has_cached: bool,
}

#[cfg(windows)]
impl DxgiState {
    fn init(config: &RegionsConfig) -> Result<Self, Box<dyn Error>> {
        use windows::core::Interface;
        use windows::Win32::Foundation::HMODULE;
        use windows::Win32::Graphics::Direct3D::{
            D3D_DRIVER_TYPE_HARDWARE, D3D_FEATURE_LEVEL_11_0,
        };
        use windows::Win32::Graphics::Direct3D11::{
            D3D11CreateDevice, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_SDK_VERSION,
        };
        use windows::Win32::Graphics::Dxgi::{IDXGIDevice, IDXGIOutput1};

        let mut device = None;
        let mut context = None;
        let feature_levels = [D3D_FEATURE_LEVEL_11_0];
        unsafe {
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_HARDWARE,
                HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                Some(&feature_levels),
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                Some(&mut context),
            )?;
        }
        let device = device.ok_or("D3D11CreateDevice returned no device")?;
        let context = context.ok_or("D3D11CreateDevice returned no context")?;
        let dxgi_device: IDXGIDevice = device.cast()?;
        let adapter = unsafe { dxgi_device.GetAdapter()? };

        let contains_all = |left: i32, top: i32, right: i32, bottom: i32| -> bool {
            [
                config.player_health,
                config.opponent_health,
                config.play_area,
            ]
            .into_iter()
            .all(|r| {
                r.left >= left
                    && r.top >= top
                    && (r.left + r.width as i32) <= right
                    && (r.top + r.height as i32) <= bottom
            })
        };

        let mut matched: Option<(IDXGIOutput1, i32, i32, usize, usize)> = None;
        let mut idx = 0u32;
        while let Ok(output) = unsafe { adapter.EnumOutputs(idx) } {
            idx += 1;
            let desc = unsafe { output.GetDesc()? };
            let rect = desc.DesktopCoordinates;
            if contains_all(rect.left, rect.top, rect.right, rect.bottom) {
                let output1: IDXGIOutput1 = output.cast()?;
                let w = (rect.right - rect.left).max(0) as usize;
                let h = (rect.bottom - rect.top).max(0) as usize;
                matched = Some((output1, rect.left, rect.top, w, h));
                break;
            }
        }

        let (output1, origin_x, origin_y, width, height) = matched.ok_or(
            "No single DXGI output contains all configured regions (multi-monitor span or out of bounds)",
        )?;
        let duplication = unsafe { output1.DuplicateOutput(&device)? };

        Ok(Self {
            device,
            context,
            duplication,
            staging: None,
            staging_dims: (0, 0),
            origin_x,
            origin_y,
            width,
            height,
            cached_bgra: vec![0u8; width * height * 4],
            has_cached: false,
        })
    }

    fn acquire_and_copy(&mut self, timeout_ms: u32) -> Result<bool, windows::core::Error> {
        use windows::core::Interface;
        use windows::Win32::Graphics::Direct3D11::{
            ID3D11Texture2D, D3D11_CPU_ACCESS_READ, D3D11_MAPPED_SUBRESOURCE, D3D11_MAP_READ,
            D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;
        use windows::Win32::Graphics::Dxgi::{DXGI_ERROR_WAIT_TIMEOUT, DXGI_OUTDUPL_FRAME_INFO};

        let mut frame_info = DXGI_OUTDUPL_FRAME_INFO::default();
        let mut resource = None;
        let acquire_res = unsafe {
            self.duplication
                .AcquireNextFrame(timeout_ms, &mut frame_info, &mut resource)
        };
        if let Err(err) = acquire_res {
            if err.code() == DXGI_ERROR_WAIT_TIMEOUT {
                return Ok(false);
            }
            return Err(err);
        }

        let copy_result = (|| -> Result<(), windows::core::Error> {
            let res = resource.expect("DXGI AcquireNextFrame succeeded without resource");
            let tex: ID3D11Texture2D = res.cast()?;
            let mut src_desc = D3D11_TEXTURE2D_DESC::default();
            unsafe { tex.GetDesc(&mut src_desc) };

            if self.staging.is_none() || self.staging_dims != (src_desc.Width, src_desc.Height) {
                let mut staging_desc = src_desc;
                staging_desc.Usage = D3D11_USAGE_STAGING;
                staging_desc.BindFlags = 0;
                staging_desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0 as u32;
                staging_desc.MiscFlags = 0;
                if staging_desc.Format
                    == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN
                {
                    staging_desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
                }
                let mut staging_tex = None;
                unsafe {
                    self.device
                        .CreateTexture2D(&staging_desc, None, Some(&mut staging_tex))?;
                }
                self.staging = staging_tex;
                self.staging_dims = (src_desc.Width, src_desc.Height);
                self.width = src_desc.Width as usize;
                self.height = src_desc.Height as usize;
                self.cached_bgra.resize(self.width * self.height * 4, 0);
            }

            let staging = self.staging.as_ref().expect("staging texture initialized");
            unsafe {
                self.context.CopyResource(staging, &tex);
            }

            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            unsafe {
                self.context
                    .Map(staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
            }

            let row_bytes = self.width * 4;
            let src_pitch = mapped.RowPitch as usize;
            let src_base = mapped.pData as *const u8;
            for y in 0..self.height {
                let dst_off = y * row_bytes;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src_base.add(y * src_pitch),
                        self.cached_bgra.as_mut_ptr().add(dst_off),
                        row_bytes,
                    );
                }
            }

            unsafe {
                self.context.Unmap(staging, 0);
            }
            self.has_cached = true;
            Ok(())
        })();

        let _ = unsafe { self.duplication.ReleaseFrame() };
        copy_result?;
        Ok(true)
    }
}

/// Low-latency DXGI Desktop Duplication capture (Windows 8+, 100% external).
pub struct DxgiRegionCapture {
    config: RegionsConfig,
    #[cfg(windows)]
    state: DxgiState,
}

impl DxgiRegionCapture {
    pub fn new(config: RegionsConfig) -> Result<Self, Box<dyn Error>> {
        #[cfg(windows)]
        {
            let state = DxgiState::init(&config)?;
            Ok(Self { config, state })
        }
        #[cfg(not(windows))]
        {
            let _ = config;
            Err("DxgiRegionCapture is only supported on Windows".into())
        }
    }
}

impl FrameCapture for DxgiRegionCapture {
    fn grab_all(&mut self) -> Result<CapturedFrames, Box<dyn Error>> {
        #[cfg(windows)]
        {
            use windows::Win32::Graphics::Dxgi::DXGI_ERROR_ACCESS_LOST;

            let timeout = if self.state.has_cached { 8 } else { 50 };
            match self.state.acquire_and_copy(timeout) {
                Ok(_) => {}
                Err(err) if err.code() == DXGI_ERROR_ACCESS_LOST => {
                    self.state = DxgiState::init(&self.config)?;
                    let _ = self.state.acquire_and_copy(50)?;
                }
                Err(err) => return Err(err.into()),
            }

            if !self.state.has_cached {
                // Static desktop with zero dirty frames on the very first poll: seed via GDI.
                let mut gdi = Win32RegionCapture::new(self.config.clone());
                return gdi.grab_all();
            }

            Ok(CapturedFrames {
                player_health: crop_bgra_region(
                    &self.state.cached_bgra,
                    self.state.width,
                    self.state.height,
                    self.state.origin_x,
                    self.state.origin_y,
                    self.config.player_health,
                )?,
                opponent_health: crop_bgra_region(
                    &self.state.cached_bgra,
                    self.state.width,
                    self.state.height,
                    self.state.origin_x,
                    self.state.origin_y,
                    self.config.opponent_health,
                )?,
                play_area: crop_bgra_region(
                    &self.state.cached_bgra,
                    self.state.width,
                    self.state.height,
                    self.state.origin_x,
                    self.state.origin_y,
                    self.config.play_area,
                )?,
            })
        }
        #[cfg(not(windows))]
        {
            Err("DxgiRegionCapture is only supported on Windows".into())
        }
    }

    fn backend_name(&self) -> &'static str {
        "DXGI Desktop Duplication"
    }
}

/// Construct a `FrameCapture` backend according to `backend` (`Auto` prefers DXGI, falls back to GDI).
pub fn create_capture(
    config: RegionsConfig,
    backend: CaptureBackend,
) -> Result<Box<dyn FrameCapture>, Box<dyn Error>> {
    match backend {
        CaptureBackend::Gdi => Ok(Box::new(Win32RegionCapture::new(config))),
        CaptureBackend::Dxgi => Ok(Box::new(DxgiRegionCapture::new(config)?)),
        CaptureBackend::Auto => match DxgiRegionCapture::new(config.clone()) {
            Ok(dxgi) => Ok(Box::new(dxgi)),
            Err(err) => {
                eprintln!("[capture] DXGI Desktop Duplication unavailable ({err}); falling back to Win32 GDI BitBlt");
                Ok(Box::new(Win32RegionCapture::new(config)))
            }
        },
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

    #[test]
    fn test_crop_bgra_region_extracts_subrect_and_validates_bounds() {
        let mut src = vec![0u8; 10 * 8 * 4];
        // Mark pixel (4, 3) in source with unique BGRA
        let off = (3 * 10 + 4) * 4;
        src[off] = 11;
        src[off + 1] = 22;
        src[off + 2] = 33;
        src[off + 3] = 255;

        let region = Region {
            left: 102,
            top: 202,
            width: 4,
            height: 3,
        };
        // Origin at (100, 200) -> relative (2, 2); source pixel (4, 3) becomes crop (2, 1)
        let cropped = crop_bgra_region(&src, 10, 8, 100, 200, region).unwrap();
        assert_eq!(cropped.width, 4);
        assert_eq!(cropped.height, 3);
        let dst_off = (4 + 2) * 4;
        assert_eq!(&cropped.bgra[dst_off..dst_off + 4], &[11, 22, 33, 255]);

        let oob = Region {
            left: 95,
            top: 200,
            width: 4,
            height: 3,
        };
        assert!(crop_bgra_region(&src, 10, 8, 100, 200, oob).is_err());
    }

    #[test]
    fn test_regions_config_to_file_roundtrip() {
        let cfg = RegionsConfig {
            player_health: Region {
                left: 100,
                top: 40,
                width: 500,
                height: 20,
            },
            opponent_health: Region {
                left: 1300,
                top: 40,
                width: 500,
                height: 20,
            },
            play_area: Region {
                left: 200,
                top: 200,
                width: 1500,
                height: 700,
            },
        };
        let path = std::env::temp_dir().join(format!(
            "flybrain_tekken_regions_{}.json",
            std::process::id()
        ));
        cfg.to_file(&path).unwrap();
        let reloaded = RegionsConfig::from_file(&path).unwrap();
        assert_eq!(reloaded, cfg);
        let _ = fs::remove_file(&path);
    }
}
