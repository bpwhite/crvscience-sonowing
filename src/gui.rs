// Copyright (C) 2026 CRV Science Network (https://crvscience.com)
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://gnu.org>.

//! Native `eframe` / `egui` `0.31` Bioacoustic Sonic & Ultrasonic Workstation (`v1.1.0`):
//! - Startup Calibration Hub (`AppStage::StartupHub`, 9 presets, bypassable via `--skip-hub`)
//! - Live Microphone Spectrogram Stream (`cpal` USB/Ultrasonic UAC2 + Simulated 192 kHz stream + Freeze Buffer)
//! - Multi-Harmonic Stack Overtone Contours (`2f0..5f0`) & Inspector Harmonic Ladder (`f0`, `HNR dB`, Inharmonicity)
//! - Unsupervised Syllable/Pulse `MFCC` + `UMAP`-Style 2D Manifold Scatter & `k`-Means++ Silhouette Dock Tab

use crate::call_extractor::{
    extract_calls, BehavioralPhase, DetectedCallEvent, DetectionMode, DetectorConfig, TaxonDomain,
};
use crate::dsp::{
    bandpass_zero_phase, compute_stft, compute_tkeo, downsample_waveform_minmax,
    extract_zero_crossing_dots, Spectrogram, StftConfig, WindowFunction,
};
use crate::exporters::{
    analyze_call_bouts, build_recording_inspection_report, compute_acoustic_band_budget,
    compute_acoustic_niche_partitioning, compute_atmospheric_detection_summary,
    compute_echolocation_kinematics, compute_guild_biodiversity, compute_prey_sonar_audit,
    export_acoustic_niche_csv, export_atmospheric_detection_csv,
    export_classifier_diagnostic_files, export_echolocation_kinematics_csv, export_prey_sonar_csv,
    export_recording_inspection_json, write_calls_csv, write_raven_selection_table,
    AtmosphericAcousticConditions, BatchClassifierDiagnosticReport, SignedWorksetEnvelope,
    WorksetPayload,
};
use crate::harmonic_tracker::{analyze_harmonic_stacks, HarmonicStackProfile};
use crate::live_mic::LiveMicEngine;
use crate::mfcc_cluster::{
    analyze_repertoire_clusters, ClusterCountMode, ManifoldClusterConfig, RepertoireClusterReport,
};
use crate::soundscape_indices::{compute_soundscape_indices, SoundscapeIndices};
use crate::storage::{SavedSessionSummary, SonoWingRepository};
use crate::synth_presets::{synthesize_preset, BuiltinPreset, PresetCategory};
use crate::taxa_library::reference_species_catalog;
use crate::ultrasonic_audio::{
    render_audible_recording, AuditionMode, UltrasonicAudioPlayer,
};
use crate::wav_guano::{
    load_wav_file, load_zc_dot_table, reconstruct_waveform_from_zc, write_wav_with_guano,
    write_zc_dot_table, BioAcousticRecording, GuanoMetadata, ZeroCrossDot, ZeroCrossSequence,
};
use eframe::egui::{
    self, Color32, ColorImage, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, StrokeKind,
    TextureHandle, TextureOptions, Vec2,
};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SonoPaletteAction {
    LoadPreset(BuiltinPreset),
    StftBatFm,
    StftBatCf,
    StftAvianNfc,
    SetPalette(ColormapPalette),
    ToggleLogFreqAxis,
    ResetZoom,
    ToggleBandpass,
    ToggleMedianDenoise,
    SetDetectionMode(DetectionMode),
    ExportClassifierDiagnostic,
    ExportInspectionJson,
    ExportAtmosphericRangeCsv,
    ExportEcholocationKinematicsCsv,
    ExportAcousticNicheCsv,
    ExportPreySonarCsv,
    ExportSessionBundle,
    ExportRavenTable,
    ExportCallsCsv,
    ExportWorkset,
    QuickSaveSqlite,
}

fn fuzzy_sonowing_score(query: &str, candidate: &str) -> Option<i32> {
    let q: Vec<char> = query.trim().to_ascii_lowercase().chars().collect();
    if q.is_empty() {
        return Some(0);
    }
    let cand_lower = candidate.to_ascii_lowercase();
    if let Some(pos) = cand_lower.find(&q.iter().collect::<String>()) {
        return Some(200 - pos as i32);
    }
    let mut qi = 0usize;
    let mut score = 0i32;
    let mut prev_match = false;
    for ch in cand_lower.chars() {
        if qi < q.len() && ch == q[qi] {
            score += if prev_match { 12 } else { 5 };
            prev_match = true;
            qi += 1;
        } else {
            prev_match = false;
        }
    }
    if qi == q.len() {
        Some(score)
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppStage {
    StartupHub,
    Workstation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColormapPalette {
    MagmaBio,
    ViridisField,
    InfernoContrast,
    CividisUniform,
    GrayscalePublication,
}

const fn build_lut_256(anchors: [[u8; 3]; 17]) -> [[u8; 3]; 256] {
    let mut lut = [[0u8; 3]; 256];
    let mut i = 0usize;
    while i < 256 {
        let scaled = i * 16;
        let seg = scaled / 255;
        let seg_clamped = if seg >= 16 { 15 } else { seg };
        let rem = scaled - seg_clamped * 255;
        let a = anchors[seg_clamped];
        let b = anchors[seg_clamped + 1];
        let r = (a[0] as usize * (255 - rem) + b[0] as usize * rem + 127) / 255;
        let g = (a[1] as usize * (255 - rem) + b[1] as usize * rem + 127) / 255;
        let bl = (a[2] as usize * (255 - rem) + b[2] as usize * rem + 127) / 255;
        lut[i] = [r as u8, g as u8, bl as u8];
        i += 1;
    }
    lut
}

const MAGMA_LUT_256: [[u8; 3]; 256] = build_lut_256([
    [0, 0, 4], [12, 9, 38], [29, 17, 71], [51, 16, 104],
    [79, 18, 123], [106, 28, 129], [134, 39, 129], [163, 48, 126],
    [192, 58, 118], [219, 73, 104], [239, 96, 89], [250, 125, 81],
    [254, 157, 108], [254, 188, 129], [253, 217, 155], [252, 238, 179],
    [252, 253, 191],
]);

const VIRIDIS_LUT_256: [[u8; 3]; 256] = build_lut_256([
    [68, 1, 84], [72, 24, 106], [71, 45, 123], [62, 74, 137],
    [54, 92, 141], [46, 109, 142], [38, 130, 142], [31, 150, 139],
    [34, 168, 132], [53, 183, 121], [84, 197, 104], [122, 209, 81],
    [165, 219, 54], [202, 225, 31], [229, 228, 25], [244, 230, 30],
    [253, 231, 37],
]);

const INFERNO_LUT_256: [[u8; 3]; 256] = build_lut_256([
    [0, 0, 4], [16, 7, 45], [42, 11, 84], [74, 12, 107],
    [105, 22, 110], [137, 34, 106], [168, 46, 95], [196, 61, 79],
    [220, 81, 59], [237, 105, 37], [248, 133, 15], [252, 165, 10],
    [248, 196, 33], [241, 226, 85], [243, 244, 132], [249, 251, 152],
    [252, 255, 164],
]);

const CIVIDIS_LUT_256: [[u8; 3]; 256] = build_lut_256([
    [0, 32, 76], [0, 44, 105], [27, 56, 110], [55, 69, 108],
    [77, 83, 107], [97, 98, 110], [116, 114, 115], [134, 131, 120],
    [154, 147, 120], [174, 163, 114], [195, 179, 102], [216, 196, 87],
    [237, 213, 68], [250, 222, 54], [253, 228, 48], [254, 231, 51],
    [254, 232, 56],
]);

const GRAYSCALE_LUT_256: [[u8; 3]; 256] = build_lut_256([
    [246, 247, 249], [231, 233, 236], [216, 218, 223], [200, 203, 209],
    [184, 188, 195], [168, 172, 180], [151, 156, 165], [135, 140, 150],
    [118, 124, 134], [102, 107, 118], [86, 91, 101], [71, 75, 85],
    [56, 60, 69], [43, 47, 54], [30, 33, 39], [19, 22, 26],
    [10, 12, 16],
]);

impl ColormapPalette {
    pub const ALL: [Self; 5] = [
        Self::MagmaBio,
        Self::ViridisField,
        Self::InfernoContrast,
        Self::CividisUniform,
        Self::GrayscalePublication,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::MagmaBio => "Magma (256-LUT Dark Nocturnal)",
            Self::ViridisField => "Viridis (256-LUT Perceptual Uniform)",
            Self::InfernoContrast => "Inferno (256-LUT High Ultrasonic SNR)",
            Self::CividisUniform => "Cividis (256-LUT Colorblind Safe)",
            Self::GrayscalePublication => "Inverted Grayscale (256-LUT Print)",
        }
    }

    pub fn lut_256(&self) -> &'static [[u8; 3]; 256] {
        match self {
            Self::MagmaBio => &MAGMA_LUT_256,
            Self::ViridisField => &VIRIDIS_LUT_256,
            Self::InfernoContrast => &INFERNO_LUT_256,
            Self::CividisUniform => &CIVIDIS_LUT_256,
            Self::GrayscalePublication => &GRAYSCALE_LUT_256,
        }
    }

    pub fn map_unit(self, t_raw: f32) -> Color32 {
        let idx = (t_raw.clamp(0.0, 1.0) * 255.0).round() as usize;
        let [r, g, b] = self.lut_256()[idx.min(255)];
        Color32::from_rgb(r, g, b)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BottomDockTab {
    CallsTable,
    MfccUmapClusters,
    ZeroCrossingTrace,
    SoundscapeIndices,
    GuanoMetadata,
    AuditionAndExport,
}

#[derive(Debug, Clone)]
pub struct GuanoEditorDraft {
    pub species_auto_id: String,
    pub species_manual_id: String,
    pub timestamp: String,
    pub loc_lat: String,
    pub loc_lon: String,
    pub loc_elev_m: String,
    pub make: String,
    pub model: String,
    pub firmware_version: String,
    pub samplerate_hz: String,
    pub te_factor: String,
    pub temp_c: String,
    pub humidity_pct: String,
    pub note: String,
    pub extra_fields: BTreeMap<String, String>,
}

impl GuanoEditorDraft {
    pub fn from_guano(guano: Option<&GuanoMetadata>, sr_hz: u32, _dur_s: f64) -> Self {
        let g = guano.cloned().unwrap_or_else(GuanoMetadata::new_v1);
        Self {
            species_auto_id: g.species_auto_id.join(", "),
            species_manual_id: g.species_manual_id.join(", "),
            timestamp: g.timestamp.unwrap_or_default(),
            loc_lat: g.loc_position.map(|(lat, _)| format!("{lat:.6}")).unwrap_or_default(),
            loc_lon: g.loc_position.map(|(_, lon)| format!("{lon:.6}")).unwrap_or_default(),
            loc_elev_m: g.loc_elevation_m.map(|v| format!("{v:.1}")).unwrap_or_default(),
            make: g.make.unwrap_or_default(),
            model: g.model.unwrap_or_default(),
            firmware_version: g.firmware_version.unwrap_or_default(),
            samplerate_hz: g.samplerate_hz.unwrap_or(sr_hz).to_string(),
            te_factor: g.time_expansion.unwrap_or(1).to_string(),
            temp_c: g.temperature_ext_c.map(|v| format!("{v:.1}")).unwrap_or_default(),
            humidity_pct: g.humidity_pct.map(|v| format!("{v:.1}")).unwrap_or_default(),
            note: g.note.unwrap_or_default(),
            extra_fields: g.extra_fields,
        }
    }

    pub fn to_guano(&self, recording_dur_s: f64) -> Result<GuanoMetadata, String> {
        let sr_trim = self.samplerate_hz.trim();
        let samplerate_hz = if sr_trim.is_empty() {
            None
        } else {
            let sr = sr_trim
                .parse::<u32>()
                .map_err(|_| format!("Invalid Samplerate '{sr_trim}' (expected positive integer Hz)"))?;
            if sr == 0 {
                return Err("Samplerate must be > 0 Hz".to_string());
            }
            Some(sr)
        };

        let te_trim = self.te_factor.trim();
        let time_expansion = if te_trim.is_empty() {
            None
        } else {
            let te = te_trim
                .parse::<u32>()
                .map_err(|_| format!("Invalid TE factor '{te_trim}' (expected integer >= 1)"))?;
            if te == 0 {
                return Err("TE factor must be >= 1".to_string());
            }
            Some(te)
        };

        let lat_trim = self.loc_lat.trim();
        let lon_trim = self.loc_lon.trim();
        let loc_position = match (lat_trim.is_empty(), lon_trim.is_empty()) {
            (true, true) => None,
            (false, false) => {
                let lat = lat_trim
                    .parse::<f64>()
                    .map_err(|_| format!("Invalid Latitude '{lat_trim}'"))?;
                let lon = lon_trim
                    .parse::<f64>()
                    .map_err(|_| format!("Invalid Longitude '{lon_trim}'"))?;
                if !(-90.0..=90.0).contains(&lat) {
                    return Err(format!("Latitude {lat} out of range [-90, 90]"));
                }
                if !(-180.0..=180.0).contains(&lon) {
                    return Err(format!("Longitude {lon} out of range [-180, 180]"));
                }
                Some((lat, lon))
            }
            _ => {
                return Err("Specify both Latitude and Longitude, or leave both blank".to_string());
            }
        };

        let loc_elevation_m = parse_optional_f64(&self.loc_elev_m, "Elevation (m)")?;
        let temperature_ext_c = parse_optional_f64(&self.temp_c, "Temperature (C)")?;
        let humidity_pct = parse_optional_f64(&self.humidity_pct, "Humidity (%)")?;
        if let Some(rh) = humidity_pct {
            if !(0.0..=100.0).contains(&rh) {
                return Err(format!("Humidity {rh:.1}% out of range [0, 100]"));
            }
        }

        let parse_id_list = |raw: &str| -> Vec<String> {
            raw.split([',', ';'])
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        };
        let opt_str = |raw: &str| -> Option<String> {
            let t = raw.trim();
            if t.is_empty() {
                None
            } else {
                Some(t.to_string())
            }
        };

        Ok(GuanoMetadata {
            version: "1.0".to_string(),
            timestamp: opt_str(&self.timestamp),
            samplerate_hz,
            length_s: Some(recording_dur_s),
            make: opt_str(&self.make),
            model: opt_str(&self.model),
            firmware_version: opt_str(&self.firmware_version),
            loc_position,
            loc_elevation_m,
            temperature_ext_c,
            humidity_pct,
            time_expansion,
            species_auto_id: parse_id_list(&self.species_auto_id),
            species_manual_id: parse_id_list(&self.species_manual_id),
            note: opt_str(&self.note),
            extra_fields: self.extra_fields.clone(),
        })
    }
}

fn parse_optional_f64(raw: &str, label: &str) -> Result<Option<f64>, String> {
    let t = raw.trim();
    if t.is_empty() {
        Ok(None)
    } else {
        let v = t
            .parse::<f64>()
            .map_err(|_| format!("Invalid {label} '{t}'"))?;
        if !v.is_finite() {
            return Err(format!("{label} must be finite"));
        }
        Ok(Some(v))
    }
}

const CLUSTER_COLORS: [Color32; 6] = [
    Color32::from_rgb(82, 214, 203),
    Color32::from_rgb(247, 185, 85),
    Color32::from_rgb(255, 107, 147),
    Color32::from_rgb(138, 162, 255),
    Color32::from_rgb(118, 235, 132),
    Color32::from_rgb(232, 132, 255),
];

pub struct SonoWingApp {
    pub stage: AppStage,
    pub active_preset: BuiltinPreset,
    pub raw_recording: BioAcousticRecording,
    pub filtered_samples: Vec<f32>,
    pub tkeo_trace: Vec<f32>,
    pub zc_dots: Vec<ZeroCrossDot>,
    pub spectrogram: Spectrogram,
    pub detected_calls: Vec<DetectedCallEvent>,
    pub harmonic_profiles: Vec<HarmonicStackProfile>,
    pub cluster_report: RepertoireClusterReport,
    pub soundscape_indices: SoundscapeIndices,

    // Live Microphone Capture Engine (v1.1.0)
    pub live_mic: LiveMicEngine,
    pub mic_prefer_ultrasonic: bool,
    pub mic_window_seconds: f64,
    last_live_refresh: Instant,

    // DSP, Clustering & Filter Controls
    pub stft_cfg: StftConfig,
    pub detector_cfg: DetectorConfig,
    pub cluster_cfg: ManifoldClusterConfig,
    pub apply_bandpass: bool,
    pub bandpass_low_khz: f64,
    pub bandpass_high_khz: f64,
    pub zc_division_ratio: u8,

    // Viewport & Display Controls
    pub palette: ColormapPalette,
    pub dynamic_range_db: f32,
    pub gain_offset_db: f32,
    pub view_start_s: f64,
    pub view_end_s: f64,
    pub freq_min_khz: f64,
    pub freq_max_khz: f64,
    pub show_ridge_overlay: bool,
    pub show_harmonics_overlay: bool,
    pub show_zc_overlay: bool,
    pub show_call_boxes: bool,
    pub show_tkeo_overlay: bool,
    pub log_freq_axis: bool,
    pub caliper_start: Option<(f64, f64)>,
    pub caliper_end: Option<(f64, f64)>,
    caliper_dragging: bool,
    pub cursor_frame: usize,
    pub selected_call_idx: Option<usize>,

    // Ultrasonic Audition & Export Controls
    pub audio_player: UltrasonicAudioPlayer,
    pub audition_mode: AuditionMode,
    pub heterodyne_carrier_khz: f64,
    pub freq_div_ratio: u8,
    pub file_path_input: String,
    pub export_dir_input: String,
    pub slot_name_input: String,
    pub status_banner: String,
    pub current_source_path: Option<PathBuf>,
    pub current_preset: Option<BuiltinPreset>,
    pub guano_draft: GuanoEditorDraft,
    pub guano_error: Option<String>,

    // Modals & SQLite state
    pub show_reference_modal: bool,
    pub show_sessions_modal: bool,
    pub show_about_modal: bool,
    pub show_command_palette: bool,
    pub command_palette_query: String,
    pub command_palette_selected: usize,
    pub palette_focus_pending: bool,
    pub last_classifier_diag: Option<BatchClassifierDiagnosticReport>,
    pub recent_sessions: Vec<SavedSessionSummary>,
    db_path: PathBuf,
    spec_texture: Option<TextureHandle>,
    pub spec_dirty: bool,
}

impl SonoWingApp {
    pub fn has_spec_texture(&self) -> bool {
        self.spec_texture.is_some()
    }

    pub fn new(
        cc: &eframe::CreationContext<'_>,
        initial_file: Option<PathBuf>,
        skip_hub: bool,
        db_path: PathBuf,
    ) -> Self {
        Self::new_headless(&cc.egui_ctx, initial_file, skip_hub, db_path)
    }

    pub fn new_headless(
        ctx: &egui::Context,
        initial_file: Option<PathBuf>,
        skip_hub: bool,
        db_path: PathBuf,
    ) -> Self {
        configure_dark_scientific_theme(ctx);

        let mut current_source_path: Option<PathBuf> = None;
        let mut current_preset: Option<BuiltinPreset> = None;
        let mut init_err: Option<String> = None;
        let init_rec = if let Some(ref p) = initial_file {
            match load_any_bioacoustic_path(p) {
                Ok(rec) => {
                    current_source_path = Some(p.clone());
                    rec
                }
                Err(e) => {
                    init_err = Some(format!("Failed to load '{}': {e}", p.display()));
                    current_preset = Some(BuiltinPreset::B1MyluFeedingBuzz);
                    synthesize_preset(BuiltinPreset::B1MyluFeedingBuzz)
                }
            }
        } else {
            current_preset = Some(BuiltinPreset::B1MyluFeedingBuzz);
            synthesize_preset(BuiltinPreset::B1MyluFeedingBuzz)
        };

        let stft_cfg = StftConfig::default();
        let detector_cfg = DetectorConfig::default();
        let cluster_cfg = ManifoldClusterConfig::default();
        let dur_s = init_rec.duration_s().max(0.05);
        let nyq_khz = (init_rec.nyquist_hz() * 0.001).max(4.0);
        let init_guano_draft = GuanoEditorDraft::from_guano(
            init_rec.guano.as_ref(),
            init_rec.sample_rate_hz,
            dur_s,
        );

        let mut app = Self {
            stage: if skip_hub || initial_file.is_some() {
                AppStage::Workstation
            } else {
                AppStage::StartupHub
            },
            active_preset: BuiltinPreset::B1MyluFeedingBuzz,
            raw_recording: init_rec,
            filtered_samples: Vec::new(),
            tkeo_trace: Vec::new(),
            zc_dots: Vec::new(),
            spectrogram: Spectrogram {
                sample_rate_hz: 48_000,
                fft_size: 512,
                hop_size: 64,
                num_frames: 1,
                num_bins: 257,
                db_grid: vec![-96.0; 257],
                mag_grid: vec![0.0; 257],
                frame_peak_freq_hz: vec![0.0],
                frame_peak_dbfs: vec![-96.0],
                frame_centroid_hz: vec![0.0],
                frame_wiener_entropy: vec![1.0],
                bin_noise_floor_dbfs: vec![-96.0; 257],
            },
            detected_calls: Vec::new(),
            harmonic_profiles: Vec::new(),
            cluster_report: RepertoireClusterReport::default(),
            soundscape_indices: SoundscapeIndices {
                aci: 0.0,
                ndsi: 0.0,
                bio_index: 0.0,
                adi: 0.0,
                aei: 0.0,
                temporal_entropy_ht: 0.0,
                spectral_entropy_hf: 0.0,
                total_entropy_h: 0.0,
                ultrasonic_energy_fraction: 0.0,
                band_occupancy: Vec::new(),
            },
            live_mic: LiveMicEngine::new(),
            mic_prefer_ultrasonic: true,
            mic_window_seconds: 2.0,
            last_live_refresh: Instant::now(),
            stft_cfg,
            detector_cfg,
            cluster_cfg,
            apply_bandpass: false,
            bandpass_low_khz: 1.0,
            bandpass_high_khz: nyq_khz * 0.95,
            zc_division_ratio: 8,
            palette: ColormapPalette::MagmaBio,
            dynamic_range_db: 72.0,
            gain_offset_db: 0.0,
            view_start_s: 0.0,
            view_end_s: dur_s,
            freq_min_khz: 0.0,
            freq_max_khz: nyq_khz,
            show_ridge_overlay: true,
            show_harmonics_overlay: true,
            show_zc_overlay: false,
            show_call_boxes: true,
            show_tkeo_overlay: true,
            log_freq_axis: false,
            caliper_start: None,
            caliper_end: None,
            caliper_dragging: false,
            cursor_frame: 0,
            selected_call_idx: None,
            audio_player: UltrasonicAudioPlayer::new(),
            audition_mode: AuditionMode::TimeExpansion10x,
            heterodyne_carrier_khz: 41.0,
            freq_div_ratio: 10,
            file_path_input: initial_file
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default(),
            export_dir_input: "exports".to_string(),
            slot_name_input: "Willamette Survey v1.1".to_string(),
            status_banner: init_err.unwrap_or_else(|| {
                "SonoWing v1.1.0 Ready — MFCC/UMAP clustering, harmonic stack tracking, and live microphone capture active.".to_string()
            }),
            current_source_path,
            current_preset,
            guano_draft: init_guano_draft,
            guano_error: None,
            show_reference_modal: false,
            show_sessions_modal: false,
            show_about_modal: false,
            show_command_palette: false,
            command_palette_query: String::new(),
            command_palette_selected: 0,
            palette_focus_pending: false,
            last_classifier_diag: None,
            recent_sessions: Vec::new(),
            db_path,
            spec_texture: None,
            spec_dirty: true,
        };
        app.recompute_full_pipeline(true);
        app.sync_guano_draft();
        app.refresh_sessions_list();
        app
    }

    pub fn sync_guano_draft(&mut self) {
        self.guano_draft = GuanoEditorDraft::from_guano(
            self.raw_recording.guano.as_ref(),
            self.raw_recording.sample_rate_hz,
            self.raw_recording.duration_s(),
        );
        self.guano_error = None;
    }

    pub fn load_preset(&mut self, preset: BuiltinPreset) {
        self.live_mic.stop();
        self.audio_player.stop();
        self.active_preset = preset;
        self.current_preset = Some(preset);
        self.current_source_path = None;
        self.file_path_input.clear();
        self.raw_recording = synthesize_preset(preset);
        self.apply_bandpass = false;
        self.recompute_full_pipeline(true);
        self.sync_guano_draft();
        self.status_banner = format!(
            "Loaded preset {} — {} ({:.2} s @ {:.1} kHz, {} calls, K*={} clusters)",
            preset.code(),
            self.raw_recording.source_name,
            self.raw_recording.duration_s(),
            self.raw_recording.sample_rate_hz as f64 * 0.001,
            self.detected_calls.len(),
            self.cluster_report.optimal_k
        );
    }

    pub fn load_external_path(&mut self, path: &Path) {
        self.live_mic.stop();
        self.audio_player.stop();
        let lower_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if lower_name.ends_with(".sonoworkset.json") || lower_name.ends_with(".json") {
            self.import_workset_from_path(path);
            return;
        }
        match load_any_bioacoustic_path(path) {
            Ok(rec) => {
                self.raw_recording = rec;
                self.current_source_path = Some(path.to_path_buf());
                self.current_preset = None;
                self.file_path_input = path.display().to_string();
                self.apply_bandpass = false;
                self.recompute_full_pipeline(true);
                self.sync_guano_draft();
                self.stage = AppStage::Workstation;
                self.status_banner = format!(
                    "Loaded '{}' ({:.3} s @ {} Hz, {} calls, K*={} clusters)",
                    self.raw_recording.source_name,
                    self.raw_recording.duration_s(),
                    self.raw_recording.sample_rate_hz,
                    self.detected_calls.len(),
                    self.cluster_report.optimal_k
                );
            }
            Err(err) => {
                self.status_banner = format!("Load error: {err}");
            }
        }
    }

    pub fn recompute_full_pipeline(&mut self, reset_viewport: bool) {
        self.audio_player.stop();
        let sr = self.raw_recording.sample_rate_hz;
        let nyq_khz = (self.raw_recording.nyquist_hz() * 0.001).max(1.0);

        if reset_viewport {
            if sr >= 160_000 {
                self.stft_cfg.fft_size = 512;
                self.stft_cfg.hop_size = 64;
                self.heterodyne_carrier_khz = 41.0;
            } else {
                self.stft_cfg.fft_size = 1024;
                self.stft_cfg.hop_size = 256;
                self.heterodyne_carrier_khz = (nyq_khz * 0.5).clamp(2.0, 20.0);
            }
            self.bandpass_low_khz = if sr >= 160_000 { 15.0 } else { 1.2 };
            self.bandpass_high_khz = (nyq_khz * 0.94).max(self.bandpass_low_khz + 1.0);
        }

        self.filtered_samples = if self.apply_bandpass {
            bandpass_zero_phase(
                &self.raw_recording.samples,
                self.bandpass_low_khz * 1000.0,
                self.bandpass_high_khz * 1000.0,
                sr,
            )
        } else {
            self.raw_recording.samples.clone()
        };

        self.tkeo_trace = compute_tkeo(&self.filtered_samples);
        self.spectrogram = compute_stft(&self.filtered_samples, sr, self.stft_cfg);
        self.detected_calls =
            extract_calls(&self.filtered_samples, &self.spectrogram, self.detector_cfg);
        self.harmonic_profiles =
            analyze_harmonic_stacks(&self.detected_calls, &self.spectrogram);
        self.cluster_report = analyze_repertoire_clusters(
            &self.detected_calls,
            &self.spectrogram,
            self.cluster_cfg,
        );
        self.soundscape_indices =
            compute_soundscape_indices(&self.filtered_samples, &self.spectrogram);

        let min_zc_hz = if sr >= 120_000 { 14_000.0 } else { 600.0 };
        self.zc_dots = extract_zero_crossing_dots(
            &self.filtered_samples,
            sr,
            self.zc_division_ratio,
            0.055,
            min_zc_hz,
            self.raw_recording.nyquist_hz() * 0.96,
        );

        if reset_viewport {
            self.view_start_s = 0.0;
            self.view_end_s = self.raw_recording.duration_s().max(0.05);
            self.freq_min_khz = 0.0;
            self.freq_max_khz = nyq_khz;
            self.selected_call_idx = if self.detected_calls.is_empty() {
                None
            } else {
                Some(0)
            };
            if let Some(first) = self.detected_calls.first() {
                let mid_t = 0.5 * (first.begin_time_s + first.end_time_s);
                self.cursor_frame = self.time_to_frame(mid_t);
            } else {
                self.cursor_frame = self.spectrogram.num_frames / 2;
            }
        } else {
            self.cursor_frame = self
                .cursor_frame
                .min(self.spectrogram.num_frames.saturating_sub(1));
            if let Some(sel) = self.selected_call_idx {
                if sel >= self.detected_calls.len() {
                    self.selected_call_idx = self.detected_calls.len().checked_sub(1);
                }
            }
        }

        self.spec_dirty = true;
    }

    fn poll_live_microphone(&mut self, ctx: &egui::Context) {
        if !self.live_mic.is_capturing() {
            return;
        }
        let elapsed = self.last_live_refresh.elapsed();
        if elapsed >= Duration::from_millis(65) {
            self.live_mic.pump_if_simulated(elapsed.as_secs_f64());
            self.last_live_refresh = Instant::now();
            if let Some(live_rec) = self.live_mic.freeze_to_recording() {
                let prev_sr = self.raw_recording.sample_rate_hz;
                self.raw_recording = live_rec;
                self.current_source_path = None;
                self.current_preset = None;
                let sr_changed = prev_sr != self.raw_recording.sample_rate_hz;
                self.recompute_full_pipeline(sr_changed);
                self.sync_guano_draft();
                self.view_start_s = 0.0;
                self.view_end_s = self.raw_recording.duration_s().max(0.1);
                self.spec_dirty = true;
            }
        }
        ctx.request_repaint_after(Duration::from_millis(60));
    }

    fn poll_audio_playback(&mut self, ctx: &egui::Context) {
        if !self.audio_player.is_playing() {
            return;
        }
        if let Some(err) = self.audio_player.take_error() {
            self.audio_player.stop();
            self.status_banner = format!("Audio playback stream error: {err}");
            return;
        }
        if self.audio_player.is_finished() {
            self.audio_player.stop();
            self.status_banner = "Audible playback finished.".to_string();
            return;
        }
        if !self.audio_player.is_paused() {
            if let Some(t_s) = self.audio_player.current_source_time_s() {
                self.cursor_frame = self.time_to_frame(t_s);
            }
            ctx.request_repaint_after(Duration::from_millis(33));
        }
    }

    fn start_audio_playback(&mut self, mode: AuditionMode) {
        self.audition_mode = mode;
        let samples = if self.apply_bandpass && !self.filtered_samples.is_empty() {
            self.filtered_samples.clone()
        } else {
            self.raw_recording.samples.clone()
        };
        let playback_rec = BioAcousticRecording {
            source_name: self.raw_recording.source_name.clone(),
            sample_rate_hz: self.raw_recording.sample_rate_hz,
            raw_header_rate_hz: self.raw_recording.raw_header_rate_hz,
            channels: 1,
            encoding: self.raw_recording.encoding,
            samples,
            guano: self.raw_recording.guano.clone(),
            riff_info: self.raw_recording.riff_info.clone(),
        };
        let dur_s = playback_rec.duration_s().max(1e-6);
        let cur_t = self.spectrogram.frame_time_s(self.cursor_frame);
        let mut start_fraction = (cur_t / dur_s).clamp(0.0, 0.99);
        if start_fraction >= 0.96 {
            start_fraction = 0.0;
        }
        match self
            .audio_player
            .play_recording(&playback_rec, mode, start_fraction)
        {
            Ok(msg) => self.status_banner = msg,
            Err(err) => self.status_banner = format!("Audio playback unavailable: {err}"),
        }
    }

    fn time_to_frame(&self, t_s: f64) -> usize {
        if self.spectrogram.num_frames <= 1 {
            return 0;
        }
        let raw = (t_s * self.raw_recording.sample_rate_hz as f64)
            / (self.spectrogram.hop_size.max(1) as f64);
        (raw.round() as isize).clamp(0, (self.spectrogram.num_frames - 1) as isize) as usize
    }

    fn log_freq_bounds(&self) -> (f64, f64) {
        let f_lo = self.freq_min_khz.max(0.25);
        let f_hi = self.freq_max_khz.max(f_lo + 0.5);
        (f_lo, f_hi)
    }

    fn freq_to_norm_y(&self, f_khz: f64) -> f32 {
        if self.log_freq_axis {
            let (f_lo, f_hi) = self.log_freq_bounds();
            let ln_lo = f_lo.ln();
            let ln_hi = f_hi.ln();
            let v = (f_khz.max(f_lo).ln() - ln_lo) / (ln_hi - ln_lo).max(1e-6);
            v as f32
        } else {
            let f_span = (self.freq_max_khz - self.freq_min_khz).max(0.2);
            ((f_khz - self.freq_min_khz) / f_span) as f32
        }
    }

    fn norm_y_to_freq(&self, v_frac: f64) -> f64 {
        let v = v_frac.clamp(0.0, 1.0);
        if self.log_freq_axis {
            let (f_lo, f_hi) = self.log_freq_bounds();
            (f_lo.ln() + v * (f_hi.ln() - f_lo.ln())).exp()
        } else {
            let f_span = (self.freq_max_khz - self.freq_min_khz).max(0.2);
            self.freq_min_khz + v * f_span
        }
    }

    pub fn caliper_summary(&self) -> Option<(f64, f64, f64, f64, f64, f32)> {
        let (t0, f0) = self.caliper_start?;
        let (t1, f1) = self.caliper_end?;
        let dt_ms = (t1 - t0).abs() * 1000.0;
        let t_lo = t0.min(t1);
        let t_hi = t0.max(t1);
        let f_lo = f0.min(f1);
        let f_hi = f0.max(f1);
        if dt_ms < 0.05 || (f_hi - f_lo) < 0.05 {
            return None;
        }
        let signed_dt_ms = (t1 - t0) * 1000.0;
        let slope_khz_per_ms = if signed_dt_ms.abs() > 1e-6 {
            (f1 - f0) / signed_dt_ms
        } else {
            0.0
        };
        let fr0 = self.time_to_frame(t_lo);
        let fr1 = self.time_to_frame(t_hi).max(fr0).min(self.spectrogram.num_frames.saturating_sub(1));
        let b0 = self.spectrogram.freq_to_bin(f_lo * 1000.0);
        let b1 = self.spectrogram.freq_to_bin(f_hi * 1000.0).max(b0).min(self.spectrogram.num_bins.saturating_sub(1));
        let mut peak_db = self.stft_cfg.min_dbfs;
        for fr in fr0..=fr1 {
            for b in b0..=b1 {
                peak_db = peak_db.max(self.spectrogram.db_at(fr, b));
            }
        }
        Some((dt_ms, f_lo, f_hi, slope_khz_per_ms, t_hi - t_lo, peak_db))
    }

    fn center_view_on_selected_call(&mut self) {
        let Some(idx) = self.selected_call_idx else {
            return;
        };
        let Some(ev) = self.detected_calls.get(idx).cloned() else {
            return;
        };
        let dur_s = self.raw_recording.duration_s().max(0.05);
        let span = (self.view_end_s - self.view_start_s).clamp(0.005_f64.min(dur_s), dur_s);
        let mid_t = 0.5 * (ev.begin_time_s + ev.end_time_s);
        self.cursor_frame = self.time_to_frame(mid_t);
        if span < dur_s - 1e-6 {
            let mut ns = mid_t - 0.5 * span;
            let mut ne = ns + span;
            if ns < 0.0 {
                ne -= ns;
                ns = 0.0;
            }
            if ne > dur_s {
                ns = (ns - (ne - dur_s)).max(0.0);
                ne = dur_s;
            }
            self.view_start_s = ns;
            self.view_end_s = ne;
            self.spec_dirty = true;
        }
        self.status_banner = format!(
            "Selected Call #{} ({}, Fc {:.2} kHz, {:.1} ms)",
            ev.id,
            ev.primary_code(),
            ev.f_char_khz,
            ev.duration_ms
        );
    }

    fn rebuild_spectrogram_texture(&mut self, ctx: &egui::Context) {
        let tex_w = self.spectrogram.num_frames.clamp(1, 2048);
        let tex_h = self.spectrogram.num_bins.clamp(1, 1024);

        let f_min = self.time_to_frame(self.view_start_s);
        let f_max = self
            .time_to_frame(self.view_end_s)
            .max(f_min + 1)
            .min(self.spectrogram.num_frames);
        let frame_span = (f_max - f_min).max(1);

        let mut pixels = vec![Color32::BLACK; tex_w * tex_h];
        let ceil_db = -6.0 + self.gain_offset_db;
        let floor_db = ceil_db - self.dynamic_range_db.max(18.0);

        for row in 0..tex_h {
            let v_top = 1.0 - (row as f64 / tex_h as f64);
            let v_bot = 1.0 - ((row + 1) as f64 / tex_h as f64);
            let f_lo = self.norm_y_to_freq(v_bot.min(v_top)) * 1000.0;
            let f_hi = self.norm_y_to_freq(v_bot.max(v_top)) * 1000.0;
            let bin0 = self.spectrogram.freq_to_bin(f_lo);
            let bin1 = self
                .spectrogram
                .freq_to_bin(f_hi)
                .max(bin0)
                .min(self.spectrogram.num_bins.saturating_sub(1));

            for col in 0..tex_w {
                let fr0 = (f_min + (col * frame_span) / tex_w).min(self.spectrogram.num_frames - 1);
                let fr1 = (f_min + ((col + 1) * frame_span) / tex_w)
                    .saturating_sub(1)
                    .max(fr0)
                    .min(f_max - 1);
                let mut max_db = self.stft_cfg.min_dbfs;
                for fr in fr0..=fr1 {
                    for bin in bin0..=bin1 {
                        max_db = max_db.max(self.spectrogram.db_at(fr, bin));
                    }
                }
                let unit = (max_db - floor_db) / (ceil_db - floor_db).max(1.0);
                pixels[row * tex_w + col] = self.palette.map_unit(unit);
            }
        }

        let image = ColorImage {
            size: [tex_w, tex_h],
            pixels,
        };
        self.spec_texture =
            Some(ctx.load_texture("sonowing_spec_tex", image, TextureOptions::LINEAR));
        self.spec_dirty = false;
    }

    pub fn quick_save_sqlite(&mut self) {
        let src_path_str = self
            .current_source_path
            .as_ref()
            .map(|p| p.display().to_string());
        let preset_code = self.current_preset.map(|p| p.code());
        match SonoWingRepository::open(&self.db_path) {
            Ok(repo) => match repo.save_session_with_source(
                &self.slot_name_input,
                &self.raw_recording.source_name,
                src_path_str.as_deref(),
                preset_code,
                self.raw_recording.sample_rate_hz,
                self.raw_recording.duration_s(),
                self.raw_recording.guano.as_ref(),
                &self.detected_calls,
                &self.harmonic_profiles,
                &self.cluster_report,
                &self.soundscape_indices,
            ) {
                Ok(id) => {
                    self.status_banner = format!(
                        "Saved v1.1.0 session #{id} ('{}', K*={}) to SQLite WAL '{}'",
                        self.slot_name_input,
                        self.cluster_report.optimal_k,
                        self.db_path.display()
                    );
                    self.refresh_sessions_list();
                }
                Err(e) => self.status_banner = format!("SQLite save error: {e}"),
            },
            Err(e) => self.status_banner = format!("SQLite open error: {e}"),
        }
    }

    fn refresh_sessions_list(&mut self) {
        match SonoWingRepository::open(&self.db_path) {
            Ok(repo) => match repo.list_recent_sessions(25) {
                Ok(list) => self.recent_sessions = list,
                Err(e) => self.status_banner = format!("SQLite session list error: {e}"),
            },
            Err(e) => self.status_banner = format!("SQLite open error: {e}"),
        }
    }

    fn resolve_recording_for_payload(
        &self,
        payload: &WorksetPayload,
        hint_dir: Option<&Path>,
    ) -> (
        BioAcousticRecording,
        Option<PathBuf>,
        Option<BuiltinPreset>,
        Option<String>,
    ) {
        let mut last_err: Option<String> = None;

        if let Some(sp) = &payload.source_path {
            let p = PathBuf::from(sp);
            if p.exists() {
                match load_any_bioacoustic_path(&p) {
                    Ok(rec) => return (rec, Some(p), None, None),
                    Err(e) => last_err = Some(e),
                }
            } else {
                last_err = Some(format!("File '{}' does not exist", p.display()));
            }
        }

        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Some(dir) = hint_dir {
            candidates.push(dir.join(&payload.source_name));
        }
        if !self.file_path_input.trim().is_empty() {
            let fp = PathBuf::from(self.file_path_input.trim());
            if fp.file_name().and_then(|s| s.to_str()) == Some(payload.source_name.as_str()) {
                candidates.push(fp);
            }
        }
        candidates.push(PathBuf::from(&payload.source_name));
        candidates.push(PathBuf::from("samples").join(&payload.source_name));
        if let Some(db_parent) = self.db_path.parent() {
            if !db_parent.as_os_str().is_empty() {
                candidates.push(db_parent.join(&payload.source_name));
            }
        }
        for cand in candidates {
            if cand.exists() {
                match load_any_bioacoustic_path(&cand) {
                    Ok(rec) => return (rec, Some(cand), None, None),
                    Err(e) => last_err = Some(e),
                }
            }
        }

        if let Some(code) = &payload.preset_code {
            if let Some(preset) = BuiltinPreset::from_code(code) {
                return (synthesize_preset(preset), None, Some(preset), None);
            }
        }
        for preset in BuiltinPreset::ALL {
            let synth = synthesize_preset(preset);
            if synth.source_name == payload.source_name {
                return (synth, None, Some(preset), None);
            }
        }

        if self.raw_recording.source_name == payload.source_name
            && self.raw_recording.sample_rate_hz == payload.sample_rate_hz
            && (self.raw_recording.duration_s() - payload.duration_s).abs() < 0.05
            && !self.raw_recording.samples.is_empty()
        {
            return (
                self.raw_recording.clone(),
                self.current_source_path.clone(),
                self.current_preset,
                None,
            );
        }

        let sr = payload.sample_rate_hz.max(8_000);
        let n_samp = ((payload.duration_s.clamp(0.05, 30.0)) * sr as f64)
            .round()
            .max(512.0) as usize;
        let placeholder = BioAcousticRecording {
            source_name: payload.source_name.clone(),
            sample_rate_hz: sr,
            raw_header_rate_hz: sr,
            channels: 1,
            encoding: crate::wav_guano::SampleEncoding::IeeeF32,
            samples: vec![0.0; n_samp],
            guano: payload.guano.clone(),
            riff_info: BTreeMap::new(),
        };
        let reason = last_err.unwrap_or_else(|| "source WAV/ZC file not found on disk".to_string());
        (
            placeholder,
            None,
            None,
            Some(format!(
                "Source audio '{}' could not be reloaded ({reason}); displaying saved calls on silent placeholder.",
                payload.source_name
            )),
        )
    }

    pub fn apply_workset_payload(
        &mut self,
        payload: WorksetPayload,
        hint_dir: Option<&Path>,
    ) -> Option<String> {
        self.live_mic.stop();
        self.audio_player.stop();

        let (mut rec, resolved_path, resolved_preset, warning) =
            self.resolve_recording_for_payload(&payload, hint_dir);
        if let Some(g) = payload.guano {
            rec.guano = Some(g);
        }

        self.raw_recording = rec;
        self.current_source_path = resolved_path.clone();
        self.current_preset = resolved_preset;
        if let Some(p) = resolved_path {
            self.file_path_input = p.display().to_string();
        } else {
            self.file_path_input.clear();
        }
        if let Some(p) = resolved_preset {
            self.active_preset = p;
        }

        // Preserve saved call annotations (including manual vetting), harmonics, clusters, indices
        self.detected_calls = payload.detected_calls;
        self.harmonic_profiles = payload.harmonic_profiles;
        self.cluster_report = payload.cluster_report;
        self.soundscape_indices = payload.soundscape_indices;

        let sr = self.raw_recording.sample_rate_hz;
        let nyq_khz = (self.raw_recording.nyquist_hz() * 0.001).max(1.0);
        self.apply_bandpass = false;
        self.filtered_samples = self.raw_recording.samples.clone();
        self.tkeo_trace = compute_tkeo(&self.filtered_samples);

        if sr >= 160_000 {
            self.stft_cfg.fft_size = 512;
            self.stft_cfg.hop_size = 64;
            self.heterodyne_carrier_khz = 41.0;
        } else {
            self.stft_cfg.fft_size = 1024;
            self.stft_cfg.hop_size = 256;
            self.heterodyne_carrier_khz = (nyq_khz * 0.5).clamp(2.0, 20.0);
        }
        self.bandpass_low_khz = if sr >= 160_000 { 15.0 } else { 1.2 };
        self.bandpass_high_khz = (nyq_khz * 0.94).max(self.bandpass_low_khz + 1.0);

        self.spectrogram = compute_stft(&self.filtered_samples, sr, self.stft_cfg);
        let min_zc_hz = if sr >= 120_000 { 14_000.0 } else { 600.0 };
        self.zc_dots = extract_zero_crossing_dots(
            &self.filtered_samples,
            sr,
            self.zc_division_ratio,
            0.055,
            min_zc_hz,
            self.raw_recording.nyquist_hz() * 0.96,
        );

        self.view_start_s = 0.0;
        self.view_end_s = self.raw_recording.duration_s().max(0.05);
        self.freq_min_khz = 0.0;
        self.freq_max_khz = nyq_khz;
        self.selected_call_idx = if self.detected_calls.is_empty() {
            None
        } else {
            Some(0)
        };
        if let Some(first) = self.detected_calls.first() {
            let mid_t = 0.5 * (first.begin_time_s + first.end_time_s);
            self.cursor_frame = self.time_to_frame(mid_t);
        } else {
            self.cursor_frame = self.spectrogram.num_frames / 2;
        }

        self.spec_texture = None;
        self.spec_dirty = true;
        self.sync_guano_draft();
        self.stage = AppStage::Workstation;
        warning
    }

    pub fn load_sqlite_session(&mut self, session_id: i64) {
        match SonoWingRepository::open(&self.db_path) {
            Ok(repo) => match repo.load_session_payload(session_id) {
                Ok(payload) => {
                    let src = payload.source_name.clone();
                    let n_calls = payload.detected_calls.len();
                    if let Some(warn) = self.apply_workset_payload(payload, None) {
                        self.status_banner =
                            format!("Restored session #{session_id} ('{src}', {n_calls} calls) — {warn}");
                    } else {
                        self.status_banner = format!(
                            "Restored v1.1.0 session #{session_id} ('{src}', {n_calls} calls, spectrogram rebuilt)"
                        );
                    }
                }
                Err(e) => self.status_banner = format!("Session load failed: {e}"),
            },
            Err(e) => self.status_banner = format!("SQLite open error: {e}"),
        }
    }

    pub fn import_workset_from_path(&mut self, path: &Path) {
        match SignedWorksetEnvelope::load_verified(path) {
            Ok(env) => {
                let src = env.payload.source_name.clone();
                let n_calls = env.payload.detected_calls.len();
                if let Some(warn) = self.apply_workset_payload(env.payload, path.parent()) {
                    self.status_banner =
                        format!("Imported verified workset '{src}' ({n_calls} calls) — {warn}");
                } else {
                    self.status_banner = format!(
                        "Imported SHA-256 verified workset '{src}' ({n_calls} calls) from '{}'",
                        path.display()
                    );
                }
            }
            Err(e) => {
                self.status_banner = format!("Workset import error: {e}");
            }
        }
    }
}

impl SonoWingApp {
    pub fn ui_step(&mut self, ctx: &egui::Context) {
        self.poll_live_microphone(ctx);
        self.poll_audio_playback(ctx);

        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        if let Some(first_path) = dropped.first() {
            self.load_external_path(first_path);
        }

        let wants_kb = ctx.wants_keyboard_input();
        let (
            esc_pressed,
            ctrl_k_pressed,
            space_pressed,
            f1_pressed,
            f5_pressed,
            f9_pressed,
            left_pressed,
            right_pressed,
            zero_pressed,
            z_pressed,
            num1_pressed,
            num2_pressed,
            num3_pressed,
        ) = ctx.input(|i| {
            let cmd = i.modifiers.ctrl || i.modifiers.command;
            (
                i.key_pressed(egui::Key::Escape),
                cmd && i.key_pressed(egui::Key::K),
                i.key_pressed(egui::Key::Space),
                i.key_pressed(egui::Key::F1),
                i.key_pressed(egui::Key::F5),
                i.key_pressed(egui::Key::F9),
                i.key_pressed(egui::Key::ArrowLeft),
                i.key_pressed(egui::Key::ArrowRight),
                i.key_pressed(egui::Key::Num0),
                i.key_pressed(egui::Key::Z),
                i.key_pressed(egui::Key::Num1),
                i.key_pressed(egui::Key::Num2),
                i.key_pressed(egui::Key::Num3),
            )
        });

        if ctrl_k_pressed {
            if self.show_command_palette {
                self.show_command_palette = false;
            } else if !wants_kb {
                self.show_command_palette = true;
                self.command_palette_query.clear();
                self.command_palette_selected = 0;
                self.palette_focus_pending = true;
            }
        }
        if esc_pressed {
            if self.show_command_palette {
                self.show_command_palette = false;
            } else if self.show_about_modal {
                self.show_about_modal = false;
            } else if self.show_reference_modal {
                self.show_reference_modal = false;
            } else if self.show_sessions_modal {
                self.show_sessions_modal = false;
            } else if self.caliper_start.is_some() || self.caliper_end.is_some() {
                self.caliper_start = None;
                self.caliper_end = None;
                self.caliper_dragging = false;
            }
        }
        if f1_pressed && !self.show_command_palette {
            self.show_reference_modal = !self.show_reference_modal;
        }
        if f5_pressed && !self.show_command_palette {
            self.quick_save_sqlite();
        }
        if f9_pressed && !self.show_command_palette {
            self.refresh_sessions_list();
            self.show_sessions_modal = true;
        }
        let any_modal_open = self.show_command_palette
            || self.show_about_modal
            || self.show_reference_modal
            || self.show_sessions_modal;
        if self.stage == AppStage::Workstation && !any_modal_open && !wants_kb {
            if space_pressed {
                if self.audio_player.is_playing() {
                    self.audio_player.pause_or_resume();
                    self.status_banner = if self.audio_player.is_paused() {
                        "Paused audible playback.".to_string()
                    } else {
                        "Resumed audible playback.".to_string()
                    };
                } else {
                    self.start_audio_playback(self.audition_mode);
                }
            }
            if zero_pressed || z_pressed {
                let dur_s = self.raw_recording.duration_s().max(0.05);
                let nyq_khz = (self.raw_recording.nyquist_hz() * 0.001).max(1.0);
                self.view_start_s = 0.0;
                self.view_end_s = dur_s;
                self.freq_min_khz = 0.0;
                self.freq_max_khz = nyq_khz;
                self.spec_dirty = true;
                self.status_banner = "Reset spectrogram & waveform zoom.".to_string();
            }
            if num1_pressed {
                self.audition_mode = AuditionMode::TimeExpansion10x;
                self.status_banner = format!("Audition mode: {}", self.audition_mode.label());
            }
            if num2_pressed {
                self.audition_mode = AuditionMode::TimeExpansion20x;
                self.status_banner = format!("Audition mode: {}", self.audition_mode.label());
            }
            if num3_pressed {
                self.audition_mode = AuditionMode::Heterodyne {
                    carrier_khz: self.heterodyne_carrier_khz,
                };
                self.status_banner = format!("Audition mode: {}", self.audition_mode.label());
            }
            if (left_pressed || right_pressed) && !self.detected_calls.is_empty() {
                let len = self.detected_calls.len();
                let next_idx = match self.selected_call_idx {
                    Some(cur) if left_pressed => cur.saturating_sub(1),
                    Some(cur) if right_pressed => (cur + 1).min(len - 1),
                    _ => 0,
                };
                self.selected_call_idx = Some(next_idx);
                self.center_view_on_selected_call();
            }
        }

        if self.stage == AppStage::StartupHub {
            self.render_startup_hub(ctx);
        } else {
            self.render_top_menu_bar(ctx);
            if self.spec_dirty || self.spec_texture.is_none() {
                self.rebuild_spectrogram_texture(ctx);
            }
            self.render_status_footer(ctx);
            self.render_left_dsp_panel(ctx);
            self.render_right_inspector_panel(ctx);
            self.render_bottom_dock(ctx);
            self.render_central_waveform_and_spectrogram(ctx);
        }

        if self.show_reference_modal {
            self.render_reference_modal(ctx);
        }
        if self.show_sessions_modal {
            self.render_sessions_modal(ctx);
        }
        if self.show_about_modal {
            self.render_about_modal(ctx);
        }
        if self.show_command_palette {
            self.render_command_palette_modal(ctx);
        }
    }

    pub fn palette_commands() -> Vec<(&'static str, &'static str, SonoPaletteAction)> {
        let mut cmds = Vec::new();
        for p in BuiltinPreset::ALL {
            cmds.push((p.title(), "Species Presets", SonoPaletteAction::LoadPreset(p)));
        }
        cmds.push(("STFT: Bat FM Preset (512 pts / 64 hop / Blackman-Harris)", "Spectrogram & FFT", SonoPaletteAction::StftBatFm));
        cmds.push(("STFT: Bat CF Preset (2048 pts / 128 hop / Blackman-Harris)", "Spectrogram & FFT", SonoPaletteAction::StftBatCf));
        cmds.push(("STFT: Avian NFC Preset (1024 pts / 256 hop / Hann)", "Spectrogram & FFT", SonoPaletteAction::StftAvianNfc));
        for pal in ColormapPalette::ALL {
            cmds.push((pal.label(), "Spectrogram & FFT", SonoPaletteAction::SetPalette(pal)));
        }
        cmds.push(("Spectrogram: Toggle Logarithmic Frequency Axis (Log-kHz)", "Spectrogram & FFT", SonoPaletteAction::ToggleLogFreqAxis));
        cmds.push(("Spectrogram: Reset Full Time & Nyquist Zoom (0 / Z)", "Spectrogram & FFT", SonoPaletteAction::ResetZoom));
        cmds.push(("Filter: Toggle 4th-Order Zero-Phase Butterworth Bandpass", "Acoustic Filters", SonoPaletteAction::ToggleBandpass));
        cmds.push(("Filter: Toggle Median Per-Bin Spectral Denoising", "Acoustic Filters", SonoPaletteAction::ToggleMedianDenoise));
        for m in DetectionMode::ALL {
            cmds.push((m.label(), "Acoustic Filters", SonoPaletteAction::SetDetectionMode(m)));
        }
        cmds.push(("Export: Batch Classifier SNR & Confusion Matrix (JSON + CSV)", "Exports", SonoPaletteAction::ExportClassifierDiagnostic));
        cmds.push(("Export: Full Inspection Report JSON (Bouts, IPI CV, Soundscape, GUANO)", "Exports", SonoPaletteAction::ExportInspectionJson));
        cmds.push(("Export: ISO 9613-1 Atmospheric Attenuation & Active-Space Range CSV", "Exports", SonoPaletteAction::ExportAtmosphericRangeCsv));
        cmds.push(("Export: Echolocation Clutter, Overlap Window (OFW) & Doppler Kinematics CSV", "Exports", SonoPaletteAction::ExportEcholocationKinematicsCsv));
        cmds.push(("Export: Acoustic Niche Partitioning, Pianka O_jk & TBP CSV", "Exports", SonoPaletteAction::ExportAcousticNicheCsv));
        cmds.push(("Export: Rayleigh-Mie Active Sonar Prey-Detection Horizon CSV", "Exports", SonoPaletteAction::ExportPreySonarCsv));
        cmds.push(("Export: Full Session Bundle (Raven + CSV + Inspection JSON)", "Exports", SonoPaletteAction::ExportSessionBundle));
        cmds.push(("Export: Raven Pro 1.6 Selection Table (.selections.txt)", "Exports", SonoPaletteAction::ExportRavenTable));
        cmds.push(("Export: NABat / Avian Summary CSV", "Exports", SonoPaletteAction::ExportCallsCsv));
        cmds.push(("Export: SHA-256 Verified .sonoworkset.json", "Exports", SonoPaletteAction::ExportWorkset));
        cmds.push(("Session: Quick Save to SQLite WAL (F5)", "Session", SonoPaletteAction::QuickSaveSqlite));
        cmds
    }

    pub fn filtered_palette_commands(&self) -> Vec<(&'static str, &'static str, SonoPaletteAction)> {
        let q = self.command_palette_query.trim();
        let all = Self::palette_commands();
        if q.is_empty() {
            return all;
        }
        let mut scored: Vec<(i32, (&'static str, &'static str, SonoPaletteAction))> = all
            .into_iter()
            .filter_map(|item| {
                let hay = format!("{} {}", item.1, item.0);
                fuzzy_sonowing_score(q, &hay).map(|s| (s, item))
            })
            .collect();
        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1 .0.cmp(b.1 .0)));
        scored.into_iter().map(|(_, item)| item).collect()
    }

    pub fn execute_palette_action(&mut self, action: SonoPaletteAction) {
        match action {
            SonoPaletteAction::LoadPreset(p) => {
                self.load_preset(p);
                self.stage = AppStage::Workstation;
            }
            SonoPaletteAction::StftBatFm => {
                self.stft_cfg.fft_size = 512;
                self.stft_cfg.hop_size = 64;
                self.stft_cfg.window = WindowFunction::BlackmanHarris4;
                self.detector_cfg.mode = DetectionMode::BatUltrasonicOnly;
                self.recompute_full_pipeline(false);
                self.status_banner = "Applied STFT Bat FM preset (512/64)".to_string();
            }
            SonoPaletteAction::StftBatCf => {
                self.stft_cfg.fft_size = 2048;
                self.stft_cfg.hop_size = 128;
                self.stft_cfg.window = WindowFunction::BlackmanHarris4;
                self.detector_cfg.mode = DetectionMode::BatUltrasonicOnly;
                self.recompute_full_pipeline(false);
                self.status_banner = "Applied STFT Bat CF preset (2048/128)".to_string();
            }
            SonoPaletteAction::StftAvianNfc => {
                self.stft_cfg.fft_size = 1024;
                self.stft_cfg.hop_size = 256;
                self.stft_cfg.window = WindowFunction::Hann;
                self.detector_cfg.mode = DetectionMode::BirdAudibleOnly;
                self.recompute_full_pipeline(false);
                self.status_banner = "Applied STFT Avian NFC preset (1024/256)".to_string();
            }
            SonoPaletteAction::SetPalette(pal) => {
                self.palette = pal;
                self.spec_dirty = true;
                self.status_banner = format!("Switched colormap -> {}", pal.label());
            }
            SonoPaletteAction::ToggleLogFreqAxis => {
                self.log_freq_axis = !self.log_freq_axis;
                self.spec_dirty = true;
            }
            SonoPaletteAction::ResetZoom => {
                self.view_start_s = 0.0;
                self.view_end_s = self.raw_recording.duration_s().max(0.05);
                self.freq_min_khz = 0.0;
                self.freq_max_khz = (self.raw_recording.nyquist_hz() * 0.001).max(1.0);
                self.spec_dirty = true;
            }
            SonoPaletteAction::ToggleBandpass => {
                self.apply_bandpass = !self.apply_bandpass;
                self.recompute_full_pipeline(false);
                self.status_banner = if self.apply_bandpass {
                    format!(
                        "Enabled 4th-order zero-phase bandpass ({:.1}-{:.1} kHz)",
                        self.bandpass_low_khz, self.bandpass_high_khz
                    )
                } else {
                    "Disabled zero-phase bandpass filter".to_string()
                };
            }
            SonoPaletteAction::ToggleMedianDenoise => {
                self.stft_cfg.subtract_median_noise_floor = !self.stft_cfg.subtract_median_noise_floor;
                self.recompute_full_pipeline(false);
            }
            SonoPaletteAction::SetDetectionMode(mode) => {
                self.detector_cfg.mode = mode;
                self.recompute_full_pipeline(false);
                self.status_banner = format!("Detector band -> {}", mode.label());
            }
            SonoPaletteAction::ExportClassifierDiagnostic => {
                self.export_classifier_diagnostic();
            }
            SonoPaletteAction::ExportInspectionJson => {
                self.export_inspection_json();
            }
            SonoPaletteAction::ExportAtmosphericRangeCsv => {
                self.export_atmospheric_range_csv();
            }
            SonoPaletteAction::ExportEcholocationKinematicsCsv => {
                self.export_echolocation_kinematics_csv();
            }
            SonoPaletteAction::ExportAcousticNicheCsv => {
                self.export_acoustic_niche_csv();
            }
            SonoPaletteAction::ExportPreySonarCsv => {
                self.export_prey_sonar_csv();
            }
            SonoPaletteAction::ExportSessionBundle => {
                self.export_raven_and_csv(true, true);
                self.export_inspection_json();
            }
            SonoPaletteAction::ExportRavenTable => self.export_raven_and_csv(true, false),
            SonoPaletteAction::ExportCallsCsv => self.export_raven_and_csv(false, true),
            SonoPaletteAction::ExportWorkset => self.export_workset_envelope(),
            SonoPaletteAction::QuickSaveSqlite => self.quick_save_sqlite(),
        }
    }

    pub fn export_classifier_diagnostic(&mut self) {
        let dir = self.resolved_export_dir();
        match export_classifier_diagnostic_files(&dir, &[8.0, 12.0, 16.0, 20.0]) {
            Ok((jp, cp, rep)) => {
                self.status_banner = format!(
                    "Exported classifier SNR/confusion diagnostic ({} calls, {:.1}% precision) -> {} & {}",
                    rep.total_calls_evaluated,
                    rep.overall_precision * 100.0,
                    jp.display(),
                    cp.display()
                );
                self.last_classifier_diag = Some(rep);
            }
            Err(e) => {
                self.status_banner = format!("Classifier diagnostic export error: {e}");
            }
        }
    }

    pub fn export_inspection_json(&mut self) {
        let dir = self.resolved_export_dir();
        let stem = self
            .raw_recording
            .source_name
            .trim_end_matches(".wav")
            .trim_end_matches(".zc")
            .replace([' ', '/', '\\', ':'], "_");
        let out_path = dir.join(format!("{stem}_inspection.json"));
        let report = build_recording_inspection_report(
            &self.raw_recording.source_name,
            self.raw_recording.sample_rate_hz,
            self.raw_recording.duration_s(),
            self.raw_recording.guano.as_ref(),
            &self.spectrogram,
            &self.detected_calls,
            &self.harmonic_profiles,
            &self.cluster_report,
            &self.soundscape_indices,
        );
        match export_recording_inspection_json(&out_path, &report) {
            Ok(()) => {
                self.status_banner = format!(
                    "Exported inspection JSON ({} calls, {} bouts) -> {}",
                    report.total_calls,
                    report.bouts.len(),
                    out_path.display()
                );
            }
            Err(e) => {
                self.status_banner = format!("Inspection JSON export error: {e}");
            }
        }
    }

    pub fn export_atmospheric_range_csv(&mut self) {
        let dir = self.resolved_export_dir();
        let stem = self
            .raw_recording
            .source_name
            .trim_end_matches(".wav")
            .trim_end_matches(".zc")
            .replace([' ', '/', '\\', ':'], "_");
        let out_path = dir.join(format!("{stem}_iso9613_range.csv"));
        let cond = AtmosphericAcousticConditions {
            min_detection_snr_db: self.detector_cfg.snr_threshold_db as f64,
            ..Default::default()
        };
        let summary = compute_atmospheric_detection_summary(&self.detected_calls, &cond);
        match export_atmospheric_detection_csv(&out_path, &summary) {
            Ok(()) => {
                self.status_banner = format!(
                    "Exported ISO 9613-1 range CSV ({} calls, mean {:.1} m) -> {}",
                    summary.call_profiles.len(),
                    summary.mean_detection_range_m,
                    out_path.display()
                );
            }
            Err(e) => {
                self.status_banner = format!("Atmospheric range CSV export error: {e}");
            }
        }
    }

    pub fn export_echolocation_kinematics_csv(&mut self) {
        let dir = self.resolved_export_dir();
        let stem = self
            .raw_recording
            .source_name
            .trim_end_matches(".wav")
            .trim_end_matches(".zc")
            .replace([' ', '/', '\\', ':'], "_");
        let out_path = dir.join(format!("{stem}_echolocation_kinematics.csv"));
        let cond = AtmosphericAcousticConditions {
            min_detection_snr_db: self.detector_cfg.snr_threshold_db as f64,
            ..Default::default()
        };
        let summary = compute_echolocation_kinematics(&self.detected_calls, &cond);
        match export_echolocation_kinematics_csv(&out_path, &summary) {
            Ok(()) => {
                self.status_banner = format!(
                    "Exported echolocation kinematics CSV ({} calls, guild {}) -> {}",
                    summary.call_profiles.len(),
                    summary.dominant_foraging_guild,
                    out_path.display()
                );
            }
            Err(e) => {
                self.status_banner = format!("Echolocation kinematics CSV export error: {e}");
            }
        }
    }

    pub fn export_acoustic_niche_csv(&mut self) {
        let dir = self.resolved_export_dir();
        let stem = self
            .raw_recording
            .source_name
            .trim_end_matches(".wav")
            .trim_end_matches(".zc")
            .replace([' ', '/', '\\', ':'], "_");
        let out_path = dir.join(format!("{stem}_acoustic_niche.csv"));
        let summary = compute_acoustic_niche_partitioning(&self.detected_calls);
        match export_acoustic_niche_csv(&out_path, &summary) {
            Ok(()) => {
                self.status_banner = format!(
                    "Exported acoustic niche CSV ({} taxa, Pianka O_jk={:.3}) -> {}",
                    summary.taxon_count,
                    summary.mean_pianka_overlap,
                    out_path.display()
                );
            }
            Err(e) => {
                self.status_banner = format!("Acoustic niche CSV export error: {e}");
            }
        }
    }

    pub fn export_prey_sonar_csv(&mut self) {
        let dir = self.resolved_export_dir();
        let stem = self
            .raw_recording
            .source_name
            .trim_end_matches(".wav")
            .trim_end_matches(".zc")
            .replace([' ', '/', '\\', ':'], "_");
        let out_path = dir.join(format!("{stem}_prey_sonar.csv"));
        let cond = AtmosphericAcousticConditions {
            min_detection_snr_db: self.detector_cfg.snr_threshold_db as f64,
            ..Default::default()
        };
        let summary = compute_prey_sonar_audit(&self.detected_calls, &cond);
        match export_prey_sonar_csv(&out_path, &summary) {
            Ok(()) => {
                self.status_banner = format!(
                    "Exported prey sonar CSV ({} calls, moth {:.2} m) -> {}",
                    summary.call_profiles.len(),
                    summary.mean_medium_moth_range_m,
                    out_path.display()
                );
            }
            Err(e) => {
                self.status_banner = format!("Prey sonar CSV export error: {e}");
            }
        }
    }

    fn render_command_palette_modal(&mut self, ctx: &egui::Context) {
        let filtered = self.filtered_palette_commands();
        if !filtered.is_empty() {
            self.command_palette_selected = self.command_palette_selected.min(filtered.len() - 1);
        } else {
            self.command_palette_selected = 0;
        }
        let (up_pressed, down_pressed, enter_pressed) = ctx.input(|i| {
            (
                i.key_pressed(egui::Key::ArrowUp),
                i.key_pressed(egui::Key::ArrowDown),
                i.key_pressed(egui::Key::Enter),
            )
        });
        if up_pressed && !filtered.is_empty() {
            self.command_palette_selected = if self.command_palette_selected == 0 {
                filtered.len() - 1
            } else {
                self.command_palette_selected - 1
            };
        }
        if down_pressed && !filtered.is_empty() {
            self.command_palette_selected = (self.command_palette_selected + 1) % filtered.len();
        }
        let mut exec_act: Option<SonoPaletteAction> = if enter_pressed {
            filtered.get(self.command_palette_selected).map(|(_, _, a)| *a)
        } else {
            None
        };
        let mut open = self.show_command_palette;
        egui::Window::new("Command Palette (Ctrl+K)")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_TOP, Vec2::new(0.0, 56.0))
            .default_width(560.0)
            .show(ctx, |ui| {
                let edit = ui.add(
                    egui::TextEdit::singleline(&mut self.command_palette_query)
                        .id(egui::Id::new("sonowing_cmd_palette_input"))
                        .desired_width(f32::INFINITY)
                        .hint_text("Filter bat/bird presets, STFT/FFT modes, filters, or exports..."),
                );
                if self.palette_focus_pending {
                    edit.request_focus();
                    self.palette_focus_pending = false;
                }
                if edit.changed() {
                    self.command_palette_selected = 0;
                }
                ui.add_space(4.0);
                egui::ScrollArea::vertical().max_height(280.0).show(ui, |ui| {
                    if filtered.is_empty() {
                        ui.small("No matching commands.");
                    } else {
                        for (idx, (label, group, act)) in filtered.iter().enumerate() {
                            let selected = idx == self.command_palette_selected;
                            if ui
                                .selectable_label(selected, format!("[{group}] {label}"))
                                .clicked()
                            {
                                exec_act = Some(*act);
                            }
                        }
                    }
                });
                ui.separator();
                ui.small("Up/Down: Navigate  |  Enter: Execute  |  Esc: Close");
            });
        if !open {
            self.show_command_palette = false;
        }
        if let Some(act) = exec_act {
            self.show_command_palette = false;
            self.execute_palette_action(act);
        }
    }
}

impl eframe::App for SonoWingApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.ui_step(ctx);
    }
}

fn block_on_future<F: std::future::Future>(fut: F) -> F::Output {
    use std::sync::Arc;
    struct ThreadUnparker(std::thread::Thread);
    impl std::task::Wake for ThreadUnparker {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = std::task::Waker::from(Arc::new(ThreadUnparker(std::thread::current())));
    let mut cx = std::task::Context::from_waker(&waker);
    let mut fut = std::pin::pin!(fut);
    loop {
        match fut.as_mut().poll(&mut cx) {
            std::task::Poll::Ready(val) => return val,
            std::task::Poll::Pending => std::thread::park(),
        }
    }
}

/// Render an offscreen 1600x1000 RGBA PNG screenshot without opening any OS GUI window.
pub fn render_headless_screenshot(out_path: &Path, view: u8) -> Result<(), String> {
    use eframe::egui_wgpu::{wgpu, Renderer, ScreenDescriptor};

    const WIDTH: u32 = 1600;
    const HEIGHT: u32 = 1000;
    const BYTES_PER_ROW: u32 = WIDTH * 4;

    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
    let adapter = block_on_future(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .or_else(|| {
        block_on_future(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
        }))
    })
    .ok_or_else(|| "No GPU adapter available for offscreen rendering".to_string())?;

    let (device, queue) =
        block_on_future(adapter.request_device(&wgpu::DeviceDescriptor::default(), None))
            .map_err(|e| format!("Failed to request offscreen GPU device: {e}"))?;

    let format = wgpu::TextureFormat::Rgba8Unorm;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("sonowing-offscreen-target"),
        size: wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let texture_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sonowing-offscreen-staging"),
        size: (BYTES_PER_ROW * HEIGHT) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut renderer = Renderer::new(&device, format, None, 1, false);
    let egui_ctx = egui::Context::default();
    egui_ctx.set_pixels_per_point(1.0);

    let temp_db = std::env::temp_dir().join(format!("sonowing_headless_{}.sqlite3", std::process::id()));
    let _ = std::fs::remove_file(&temp_db);

    let sample_wav = PathBuf::from("samples/MYLU_Willamette_Demo_250kHz.wav");
    let initial_file = if sample_wav.exists() {
        Some(sample_wav)
    } else {
        None
    };

    let mut app = SonoWingApp::new_headless(&egui_ctx, initial_file, true, temp_db.clone());
    app.stage = AppStage::Workstation;

    let tab_id = egui::Id::new("sonowing_bottom_tab_v11");
    match view {
        2 => {
            app.load_preset(BuiltinPreset::A4VathHarmonicStack);
            app.show_harmonics_overlay = true;
            app.show_call_boxes = true;
            app.selected_call_idx = if app.detected_calls.is_empty() { None } else { Some(0) };
            egui_ctx.data_mut(|d| d.insert_temp(tab_id, BottomDockTab::CallsTable));
        }
        3 => {
            app.selected_call_idx = if app.detected_calls.is_empty() { None } else { Some(0) };
            egui_ctx.data_mut(|d| d.insert_temp(tab_id, BottomDockTab::MfccUmapClusters));
        }
        4 => {
            app.stage = AppStage::StartupHub;
        }
        _ => {
            app.selected_call_idx = if app.detected_calls.is_empty() { None } else { Some(0) };
            egui_ctx.data_mut(|d| d.insert_temp(tab_id, BottomDockTab::CallsTable));
        }
    }

    for frame_idx in 0..4_u32 {
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(WIDTH as f32, HEIGHT as f32),
            )),
            viewports: std::iter::once((
                egui::ViewportId::ROOT,
                egui::ViewportInfo {
                    native_pixels_per_point: Some(1.0),
                    ..Default::default()
                },
            ))
            .collect(),
            time: Some(frame_idx as f64 / 60.0),
            predicted_dt: 1.0 / 60.0,
            ..Default::default()
        };
        let full_output = egui_ctx.run(raw_input, |ctx| {
            app.ui_step(ctx);
        });
        for (id, image_delta) in &full_output.textures_delta.set {
            renderer.update_texture(&device, &queue, *id, image_delta);
        }
        let paint_jobs = egui_ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
        let screen_descriptor = ScreenDescriptor {
            size_in_pixels: [WIDTH, HEIGHT],
            pixels_per_point: 1.0,
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sonowing-offscreen-encoder"),
        });
        let user_cmd_bufs = renderer.update_buffers(
            &device,
            &queue,
            &mut encoder,
            &paint_jobs,
            &screen_descriptor,
        );
        {
            let render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sonowing-offscreen-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &texture_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            let mut render_pass = render_pass.forget_lifetime();
            renderer.render(&mut render_pass, &paint_jobs, &screen_descriptor);
        }
        if frame_idx == 3 {
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &staging,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(BYTES_PER_ROW),
                        rows_per_image: Some(HEIGHT),
                    },
                },
                wgpu::Extent3d {
                    width: WIDTH,
                    height: HEIGHT,
                    depth_or_array_layers: 1,
                },
            );
        }
        queue.submit(user_cmd_bufs.into_iter().chain(std::iter::once(encoder.finish())));
        device.poll(wgpu::Maintain::Wait);
        for id in &full_output.textures_delta.free {
            renderer.free_texture(id);
        }
    }

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|e| format!("GPU readback channel error: {e}"))?
        .map_err(|e| format!("GPU buffer map failed: {e}"))?;
    let mapped = slice.get_mapped_range();

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create output directory: {e}"))?;
        }
    }
    let file = std::fs::File::create(out_path)
        .map_err(|e| format!("Failed to create PNG file {}: {e}", out_path.display()))?;
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), WIDTH, HEIGHT);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_compression(png::Compression::High);
    encoder.set_filter(png::Filter::Adaptive);
    let mut writer = encoder
        .write_header()
        .map_err(|e| format!("PNG header error: {e}"))?;
    writer
        .write_image_data(&mapped)
        .map_err(|e| format!("PNG write error: {e}"))?;
    drop(mapped);
    staging.unmap();
    let _ = std::fs::remove_file(&temp_db);
    Ok(())
}

impl SonoWingApp {
    fn render_top_menu_bar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("sonowing_top_menu").show(ctx, |ui| {
            egui::menu::bar(ui, |ui| {
                if ui
                    .button("<< Home / Presets")
                    .on_hover_text("Return to Startup Quick-Start & Preset Hub")
                    .clicked()
                {
                    self.stage = AppStage::StartupHub;
                }
                ui.separator();
                ui.strong("SonoWing v1.1.0");
                ui.separator();

                ui.menu_button("File", |ui| {
                    if ui.button("Startup Main Menu Hub").clicked() {
                        self.stage = AppStage::StartupHub;
                        ui.close_menu();
                    }
                    if ui.button("Open WAV / ZC File...").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("Bioacoustic Audio", &["wav", "WAV", "zc", "ZCF", "zcf"])
                            .pick_file()
                        {
                            self.load_external_path(&path);
                        }
                        ui.close_menu();
                    }
                    if ui.button("Import .sonoworkset.json...").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("SonoWing Workset", &["json"])
                            .pick_file()
                        {
                            self.import_workset_from_path(&path);
                        }
                        ui.close_menu();
                    }
                    if ui.button("Edit GUANO v1.0 Metadata...").clicked() {
                        let tab_id = egui::Id::new("sonowing_bottom_tab_v11");
                        ctx.data_mut(|d| d.insert_temp(tab_id, BottomDockTab::GuanoMetadata));
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui.button("Save Session to SQLite WAL (F5)").clicked() {
                        self.quick_save_sqlite();
                        ui.close_menu();
                    }
                    if ui.button("Load Saved SQLite Session (F9)").clicked() {
                        self.refresh_sessions_list();
                        self.show_sessions_modal = true;
                        ui.close_menu();
                    }
                });

                ui.menu_button("Field Presets (9)", |ui| {
                    for preset in BuiltinPreset::ALL {
                        if ui.button(preset.title()).clicked() {
                            self.load_preset(preset);
                            self.stage = AppStage::Workstation;
                            ui.close_menu();
                        }
                    }
                });

                ui.menu_button("Live Mic Capture", |ui| {
                    ui.checkbox(
                        &mut self.mic_prefer_ultrasonic,
                        "Prefer Highest USB UAC2 Rate (up to 384 kHz)",
                    );
                    if ui.button("Start Hardware Microphone (cpal)").clicked() {
                        self.last_live_refresh = Instant::now();
                        match self
                            .live_mic
                            .start_hardware_capture(self.mic_window_seconds, self.mic_prefer_ultrasonic)
                        {
                            Ok(desc) => {
                                self.stage = AppStage::Workstation;
                                self.status_banner = format!("Live Mic Active: {desc}");
                            }
                            Err(e) => self.status_banner = format!("Mic unavailable ({e})"),
                        }
                        ui.close_menu();
                    }
                    if ui
                        .button("Start Simulated 192 kHz Bat+Bird Live Stream")
                        .clicked()
                    {
                        self.last_live_refresh = Instant::now();
                        let lbl = self
                            .live_mic
                            .start_simulated_stream(self.mic_window_seconds, true);
                        self.stage = AppStage::Workstation;
                        self.status_banner = format!("Streaming: {lbl}");
                        ui.close_menu();
                    }
                    if ui.button("Freeze & Analyze Captured Buffer").clicked() {
                        if let Some(rec) = self.live_mic.freeze_to_recording() {
                            self.live_mic.stop();
                            self.raw_recording = rec;
                            self.current_source_path = None;
                            self.current_preset = None;
                            self.recompute_full_pipeline(true);
                            self.sync_guano_draft();
                            self.status_banner =
                                "Froze live microphone buffer into static analysis workspace."
                                    .to_string();
                        }
                        ui.close_menu();
                    }
                });

                ui.menu_button("View & Colormap", |ui| {
                    for pal in ColormapPalette::ALL {
                        if ui.radio(self.palette == pal, pal.label()).clicked() {
                            self.palette = pal;
                            self.spec_dirty = true;
                            ui.close_menu();
                        }
                    }
                    ui.separator();
                    if ui.button("Reset Full Time & Nyquist Zoom").clicked() {
                        self.view_start_s = 0.0;
                        self.view_end_s = self.raw_recording.duration_s().max(0.05);
                        self.freq_min_khz = 0.0;
                        self.freq_max_khz = (self.raw_recording.nyquist_hz() * 0.001).max(1.0);
                        self.spec_dirty = true;
                        ui.close_menu();
                    }
                });

                ui.menu_button("Help & Species Key", |ui| {
                    if ui
                        .button("20-Species Acoustic Reference Key & Shortcuts (F1)")
                        .clicked()
                    {
                        self.show_reference_modal = true;
                        ui.close_menu();
                    }
                    if ui.button("About SonoWing & CRV Science Network").clicked() {
                        self.show_about_modal = true;
                        ui.close_menu();
                    }
                });

                if self.live_mic.is_capturing() && ui.button("Freeze Live Mic").clicked() {
                    if let Some(rec) = self.live_mic.freeze_to_recording() {
                        self.live_mic.stop();
                        self.raw_recording = rec;
                        self.current_source_path = None;
                        self.current_preset = None;
                        self.recompute_full_pipeline(true);
                        self.sync_guano_draft();
                        self.status_banner = "Froze live microphone spectrogram buffer.".to_string();
                    }
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let live_tag = if self.live_mic.is_capturing() {
                        " [LIVE MIC] "
                    } else {
                        ""
                    };
                    ui.label(
                        egui::RichText::new(format!(
                            "{}{} | {:.1} kHz | {} calls | K*={}",
                            live_tag,
                            self.raw_recording.source_name,
                            self.raw_recording.sample_rate_hz as f64 * 0.001,
                            self.detected_calls.len(),
                            self.cluster_report.optimal_k
                        ))
                        .color(if self.live_mic.is_capturing() {
                            Color32::from_rgb(255, 118, 148)
                        } else {
                            Color32::from_rgb(135, 214, 197)
                        }),
                    );
                });
            });
        });
    }

    fn render_startup_hub(&mut self, ctx: &egui::Context) {
        let manual_path_id = egui::Id::new("sonowing_hub_manual_path_open");
        egui::CentralPanel::default()
            .frame(
                egui::Frame::NONE
                    .fill(Color32::from_rgb(13, 17, 25))
                    .inner_margin(egui::Margin::same(16)),
            )
            .show(ctx, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let avail_w = ui.available_width();
                        let container_w = avail_w.min(1140.0).max(320.0);
                        let side_pad = ((avail_w - container_w) * 0.5).max(0.0);

                        ui.horizontal_top(|ui| {
                            if side_pad > 0.5 {
                                ui.add_space(side_pad);
                            }
                            ui.vertical(|ui| {
                                ui.set_min_width(container_w);
                                ui.set_max_width(container_w);
                                ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);

                                // 1. Top Hero Masthead
                                egui::Frame::group(ui.style())
                                    .fill(Color32::from_rgb(19, 27, 40))
                                    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(46, 70, 96)))
                                    .corner_radius(CornerRadius::same(8))
                                    .inner_margin(egui::Margin::same(16))
                                    .show(ui, |hero| {
                                        let hero_w = hero.available_width().max(260.0);
                                        hero.set_min_width(hero_w);
                                        hero.set_max_width(hero_w);
                                        hero.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);

                                        hero.horizontal_wrapped(|bar| {
                                            egui::Frame::NONE
                                                .fill(Color32::from_rgb(28, 86, 110))
                                                .corner_radius(CornerRadius::same(4))
                                                .inner_margin(egui::Margin::symmetric(8, 3))
                                                .show(bar, |p| {
                                                    p.label(
                                                        egui::RichText::new("SONOWING v1.1.0 • BIOACOUSTIC LAB")
                                                            .size(11.0)
                                                            .strong()
                                                            .color(Color32::from_rgb(214, 246, 255)),
                                                    );
                                                });
                                            bar.with_layout(
                                                egui::Layout::right_to_left(egui::Align::Center),
                                                |rhs| {
                                                    if rhs
                                                        .button("20-Species Reference Key (F1)")
                                                        .clicked()
                                                    {
                                                        self.show_reference_modal = true;
                                                    }
                                                },
                                            );
                                        });
                                        hero.add_space(8.0);
                                        hero.label(
                                            egui::RichText::new(
                                                "Bat Echolocation & Avian Vocalization Workstation",
                                            )
                                            .size(22.0)
                                            .strong()
                                            .color(Color32::from_rgb(242, 247, 255)),
                                        );
                                        hero.add_space(4.0);
                                        hero.label(
                                            egui::RichText::new(
                                                "Full-spectrum 8–500 kHz WAV & Anabat zero-crossing spectrogram analysis, multi-harmonic stack tracking (f0..5f0), unsupervised MFCC/UMAP repertoire clustering, GUANO v1.0 metadata, and live microphone capture.",
                                            )
                                            .size(13.0)
                                            .color(Color32::from_rgb(176, 194, 218)),
                                        );
                                    });

                                ui.add_space(12.0);

                                // 2. Three-Column Quick-Start Row
                                ui.columns(3, |cols| {
                                    // Col 1: Open Recording
                                    {
                                        let col = &mut cols[0];
                                        let col_w = col.available_width().max(180.0);
                                        col.set_max_width(col_w);
                                        col.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
                                        egui::Frame::group(col.style())
                                            .fill(Color32::from_rgb(20, 26, 36))
                                            .stroke(Stroke::new(1.0_f32, Color32::from_rgb(44, 58, 80)))
                                            .corner_radius(CornerRadius::same(7))
                                            .inner_margin(egui::Margin::same(12))
                                            .show(col, |card| {
                                                let cw = card.available_width().max(160.0);
                                                card.set_min_width(cw);
                                                card.set_max_width(cw);
                                                card.set_min_height(158.0);
                                                card.style_mut().wrap_mode =
                                                    Some(egui::TextWrapMode::Wrap);

                                                card.label(
                                                    egui::RichText::new("1. Open Recording")
                                                        .size(14.5)
                                                        .strong()
                                                        .color(Color32::from_rgb(142, 224, 212)),
                                                );
                                                card.add_space(6.0);
                                                if card
                                                    .add_sized(
                                                        [cw, 28.0],
                                                        egui::Button::new("Browse WAV / ZC File..."),
                                                    )
                                                    .clicked()
                                                {
                                                    if let Some(path) = rfd::FileDialog::new()
                                                        .add_filter(
                                                            "Bioacoustic Audio",
                                                            &["wav", "WAV", "zc", "ZCF", "zcf"],
                                                        )
                                                        .pick_file()
                                                    {
                                                        self.file_path_input =
                                                            path.display().to_string();
                                                        self.load_external_path(&path);
                                                    }
                                                }
                                                card.add_space(4.0);
                                                if card
                                                    .add_sized(
                                                        [cw, 26.0],
                                                        egui::Button::new("Load Demo WAV"),
                                                    )
                                                    .clicked()
                                                {
                                                    let demo = PathBuf::from(
                                                        "samples/MYLU_Willamette_Demo_250kHz.wav",
                                                    );
                                                    if demo.exists() {
                                                        self.file_path_input =
                                                            demo.display().to_string();
                                                        self.load_external_path(&demo);
                                                    } else {
                                                        self.load_preset(
                                                            BuiltinPreset::B1MyluFeedingBuzz,
                                                        );
                                                        self.stage = AppStage::Workstation;
                                                    }
                                                }
                                                card.add_space(4.0);
                                                card.label(
                                                    egui::RichText::new(
                                                        "Tip: drag & drop any .wav or .zc file onto the window.",
                                                    )
                                                    .size(11.5)
                                                    .color(Color32::from_rgb(154, 170, 192)),
                                                );
                                                card.add_space(4.0);
                                                egui::CollapsingHeader::new("Enter manual file path")
                                                    .id_salt(manual_path_id)
                                                    .default_open(false)
                                                    .show(card, |manual| {
                                                        let mw = manual.available_width().max(120.0);
                                                        manual.add(
                                                            egui::TextEdit::singleline(
                                                                &mut self.file_path_input,
                                                            )
                                                            .desired_width(mw)
                                                            .hint_text("path/to/recording.wav"),
                                                        );
                                                        manual.add_space(4.0);
                                                        if manual.button("Load Path").clicked()
                                                            && !self
                                                                .file_path_input
                                                                .trim()
                                                                .is_empty()
                                                        {
                                                            let p = PathBuf::from(
                                                                self.file_path_input.trim(),
                                                            );
                                                            self.load_external_path(&p);
                                                        }
                                                    });
                                            });
                                    }

                                    // Col 2: Live Acoustic Capture
                                    {
                                        let col = &mut cols[1];
                                        let col_w = col.available_width().max(180.0);
                                        col.set_max_width(col_w);
                                        col.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
                                        egui::Frame::group(col.style())
                                            .fill(Color32::from_rgb(20, 26, 36))
                                            .stroke(Stroke::new(1.0_f32, Color32::from_rgb(44, 58, 80)))
                                            .corner_radius(CornerRadius::same(7))
                                            .inner_margin(egui::Margin::same(12))
                                            .show(col, |card| {
                                                let cw = card.available_width().max(160.0);
                                                card.set_min_width(cw);
                                                card.set_max_width(cw);
                                                card.set_min_height(158.0);
                                                card.style_mut().wrap_mode =
                                                    Some(egui::TextWrapMode::Wrap);

                                                card.label(
                                                    egui::RichText::new("2. Live Acoustic Capture")
                                                        .size(14.5)
                                                        .strong()
                                                        .color(Color32::from_rgb(138, 198, 255)),
                                                );
                                                card.add_space(6.0);
                                                if card
                                                    .add_sized(
                                                        [cw, 28.0],
                                                        egui::Button::new("Start Hardware Mic"),
                                                    )
                                                    .clicked()
                                                {
                                                    self.last_live_refresh = Instant::now();
                                                    match self.live_mic.start_hardware_capture(
                                                        self.mic_window_seconds,
                                                        self.mic_prefer_ultrasonic,
                                                    ) {
                                                        Ok(desc) => {
                                                            self.stage = AppStage::Workstation;
                                                            self.status_banner =
                                                                format!("Live Mic Active: {desc}");
                                                        }
                                                        Err(e) => {
                                                            let lbl = self
                                                                .live_mic
                                                                .start_simulated_stream(
                                                                    self.mic_window_seconds,
                                                                    true,
                                                                );
                                                            self.stage = AppStage::Workstation;
                                                            self.status_banner = format!(
                                                                "Hardware mic unavailable ({e}); launched {lbl}"
                                                            );
                                                        }
                                                    }
                                                }
                                                card.add_space(4.0);
                                                if card
                                                    .add_sized(
                                                        [cw, 26.0],
                                                        egui::Button::new(
                                                            "Simulated 192 kHz Live Stream",
                                                        ),
                                                    )
                                                    .clicked()
                                                {
                                                    self.last_live_refresh = Instant::now();
                                                    let lbl = self.live_mic.start_simulated_stream(
                                                        self.mic_window_seconds,
                                                        true,
                                                    );
                                                    self.stage = AppStage::Workstation;
                                                    self.status_banner =
                                                        format!("Streaming: {lbl}");
                                                }
                                                card.add_space(4.0);
                                                card.checkbox(
                                                    &mut self.mic_prefer_ultrasonic,
                                                    "Prefer USB UAC2 ultrasonic rate (up to 384 kHz)",
                                                );
                                            });
                                    }

                                    // Col 3: Saved Sessions & Blank Lab
                                    {
                                        let col = &mut cols[2];
                                        let col_w = col.available_width().max(180.0);
                                        col.set_max_width(col_w);
                                        col.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
                                        egui::Frame::group(col.style())
                                            .fill(Color32::from_rgb(20, 26, 36))
                                            .stroke(Stroke::new(1.0_f32, Color32::from_rgb(44, 58, 80)))
                                            .corner_radius(CornerRadius::same(7))
                                            .inner_margin(egui::Margin::same(12))
                                            .show(col, |card| {
                                                let cw = card.available_width().max(160.0);
                                                card.set_min_width(cw);
                                                card.set_max_width(cw);
                                                card.set_min_height(158.0);
                                                card.style_mut().wrap_mode =
                                                    Some(egui::TextWrapMode::Wrap);

                                                card.label(
                                                    egui::RichText::new(
                                                        "3. Saved Sessions & Blank Lab",
                                                    )
                                                    .size(14.5)
                                                    .strong()
                                                    .color(Color32::from_rgb(235, 198, 128)),
                                                );
                                                card.add_space(6.0);
                                                let lab_btn = egui::Button::new(
                                                    egui::RichText::new(
                                                        "Enter Spectrogram Lab >>",
                                                    )
                                                    .strong()
                                                    .color(Color32::from_rgb(10, 18, 26)),
                                                )
                                                .fill(Color32::from_rgb(104, 224, 198));
                                                if card.add_sized([cw, 28.0], lab_btn).clicked() {
                                                    self.stage = AppStage::Workstation;
                                                }
                                                card.add_space(4.0);
                                                if card
                                                    .add_sized(
                                                        [cw, 26.0],
                                                        egui::Button::new(format!(
                                                            "Saved SQLite Sessions ({}) [F9]",
                                                            self.recent_sessions.len()
                                                        )),
                                                    )
                                                    .clicked()
                                                {
                                                    self.refresh_sessions_list();
                                                    self.show_sessions_modal = true;
                                                }
                                                card.add_space(4.0);
                                                if card
                                                    .add_sized(
                                                        [cw, 26.0],
                                                        egui::Button::new("Import .sonoworkset.json..."),
                                                    )
                                                    .clicked()
                                                {
                                                    if let Some(path) = rfd::FileDialog::new()
                                                        .add_filter("SonoWing Workset", &["json"])
                                                        .pick_file()
                                                    {
                                                        self.import_workset_from_path(&path);
                                                    }
                                                }
                                                card.add_space(4.0);
                                                card.label(
                                                    egui::RichText::new(
                                                        "Sessions store GUANO v1.0 metadata, MFCC/UMAP clusters & Raven Pro selections in SQLite WAL.",
                                                    )
                                                    .size(11.5)
                                                    .color(Color32::from_rgb(154, 170, 192)),
                                                );
                                            });
                                    }
                                });

                                ui.add_space(16.0);
                                ui.separator();
                                ui.add_space(8.0);

                                // 3. Categorized Responsive Preset Card Sections
                                let n_cols = if container_w >= 900.0 {
                                    3
                                } else if container_w >= 580.0 {
                                    2
                                } else {
                                    1
                                };

                                for category in PresetCategory::ALL {
                                    let presets: Vec<BuiltinPreset> = BuiltinPreset::ALL
                                        .into_iter()
                                        .filter(|p| p.category() == category)
                                        .collect();

                                    let [tr, tg, tb] = category.tag_rgb();
                                    ui.horizontal(|hdr| {
                                        egui::Frame::NONE
                                            .fill(Color32::from_rgb(tr, tg, tb))
                                            .corner_radius(CornerRadius::same(4))
                                            .inner_margin(egui::Margin::symmetric(7, 2))
                                            .show(hdr, |p| {
                                                p.label(
                                                    egui::RichText::new(category.tag())
                                                        .size(10.5)
                                                        .strong()
                                                        .color(Color32::WHITE),
                                                );
                                            });
                                        hdr.label(
                                            egui::RichText::new(category.heading())
                                                .size(16.5)
                                                .strong()
                                                .color(Color32::from_rgb(230, 240, 252)),
                                        );
                                    });
                                    ui.label(
                                        egui::RichText::new(category.description())
                                            .size(12.0)
                                            .color(Color32::from_rgb(154, 172, 196)),
                                    );
                                    ui.add_space(8.0);

                                    for chunk in presets.chunks(n_cols) {
                                        ui.columns(n_cols, |cols| {
                                            for (col_idx, preset) in chunk.iter().enumerate() {
                                                let col_ui = &mut cols[col_idx];
                                                let col_w = col_ui.available_width().max(180.0);
                                                col_ui.set_max_width(col_w);
                                                col_ui.style_mut().wrap_mode =
                                                    Some(egui::TextWrapMode::Wrap);

                                                let meta = preset.hub_meta();
                                                let [pr, pg, pb] = meta.pill_rgb;
                                                let pill_col = Color32::from_rgb(pr, pg, pb);

                                                egui::Frame::group(col_ui.style())
                                                    .fill(Color32::from_rgb(20, 27, 38))
                                                    .stroke(Stroke::new(
                                                        1.0_f32,
                                                        Color32::from_rgb(44, 58, 80),
                                                    ))
                                                    .corner_radius(CornerRadius::same(7))
                                                    .inner_margin(egui::Margin::same(12))
                                                    .show(col_ui, |card| {
                                                        let inner_w =
                                                            card.available_width().max(150.0);
                                                        card.set_min_width(inner_w);
                                                        card.set_max_width(inner_w);
                                                        card.style_mut().wrap_mode =
                                                            Some(egui::TextWrapMode::Wrap);

                                                        card.horizontal_wrapped(|row| {
                                                            egui::Frame::NONE
                                                                .fill(pill_col)
                                                                .corner_radius(
                                                                    CornerRadius::same(4),
                                                                )
                                                                .inner_margin(
                                                                    egui::Margin::symmetric(7, 2),
                                                                )
                                                                .show(row, |p| {
                                                                    p.label(
                                                                        egui::RichText::new(
                                                                            meta.taxon_rate_pill,
                                                                        )
                                                                        .size(10.5)
                                                                        .strong()
                                                                        .color(Color32::WHITE),
                                                                    );
                                                                });
                                                            egui::Frame::NONE
                                                                .fill(Color32::from_rgb(35, 45, 62))
                                                                .corner_radius(
                                                                    CornerRadius::same(4),
                                                                )
                                                                .inner_margin(
                                                                    egui::Margin::symmetric(7, 2),
                                                                )
                                                                .show(row, |p| {
                                                                    p.label(
                                                                        egui::RichText::new(
                                                                            meta.band_code,
                                                                        )
                                                                        .monospace()
                                                                        .size(10.5)
                                                                        .strong()
                                                                        .color(Color32::from_rgb(
                                                                            198, 218, 242,
                                                                        )),
                                                                    );
                                                                });
                                                        });

                                                        card.add_space(6.0);
                                                        card.label(
                                                            egui::RichText::new(meta.common_name)
                                                                .size(14.5)
                                                                .strong()
                                                                .color(Color32::from_rgb(
                                                                    240, 246, 255,
                                                                )),
                                                        );
                                                        card.label(
                                                            egui::RichText::new(
                                                                meta.scientific_name,
                                                            )
                                                            .italics()
                                                            .size(12.0)
                                                            .color(Color32::from_rgb(
                                                                134, 206, 242,
                                                            )),
                                                        );
                                                        card.add_space(5.0);
                                                        card.allocate_ui_with_layout(
                                                            Vec2::new(inner_w, 46.0),
                                                            egui::Layout::top_down(
                                                                egui::Align::Min,
                                                            ),
                                                            |sig_ui| {
                                                                sig_ui.set_max_width(inner_w);
                                                                sig_ui.style_mut().wrap_mode =
                                                                    Some(egui::TextWrapMode::Wrap);
                                                                sig_ui.label(
                                                                    egui::RichText::new(
                                                                        meta.signature,
                                                                    )
                                                                    .size(11.8)
                                                                    .color(Color32::from_rgb(
                                                                        182, 196, 218,
                                                                    )),
                                                                );
                                                            },
                                                        );
                                                        card.add_space(8.0);
                                                        let btn = egui::Button::new(
                                                            egui::RichText::new(
                                                                "Launch in Spectrogram Lab >>",
                                                            )
                                                            .strong()
                                                            .color(Color32::from_rgb(12, 18, 26)),
                                                        )
                                                        .fill(Color32::from_rgb(104, 224, 198));
                                                        if card
                                                            .add_sized([inner_w, 28.0], btn)
                                                            .clicked()
                                                        {
                                                            self.load_preset(*preset);
                                                            self.stage = AppStage::Workstation;
                                                        }
                                                    });
                                            }
                                        });
                                        ui.add_space(10.0);
                                    }
                                    ui.add_space(6.0);
                                }

                                ui.add_space(6.0);
                                ui.horizontal_wrapped(|foot| {
                                    foot.label(
                                        egui::RichText::new(&self.status_banner)
                                            .size(12.0)
                                            .color(Color32::from_rgb(172, 196, 222)),
                                    );
                                    foot.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |rhs| {
                                            if rhs.button("About SonoWing").clicked() {
                                                self.show_about_modal = true;
                                            }
                                            rhs.hyperlink_to(
                                                "crvscience.com/apps",
                                                "https://crvscience.com/apps",
                                            );
                                            rhs.label(
                                                egui::RichText::new(
                                                    "Copyright CRV Science Network (GPL-3.0-or-later)",
                                                )
                                                .size(11.5)
                                                .color(Color32::from_rgb(154, 176, 204)),
                                            );
                                        },
                                    );
                                });
                            });
                        });
                    });
            });
    }

    fn render_left_dsp_panel(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("sonowing_left_dsp")
            .resizable(true)
            .default_width(295.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.strong("Live Mic & File Input");
                    ui.horizontal(|ui| {
                        if !self.live_mic.is_capturing() {
                            if ui
                                .button("Live Mic")
                                .on_hover_text("Capture live audio from default hardware microphone (falls back to simulated 192 kHz stream if unavailable)")
                                .clicked()
                            {
                                self.last_live_refresh = Instant::now();
                                if let Err(e) = self.live_mic.start_hardware_capture(
                                    self.mic_window_seconds,
                                    self.mic_prefer_ultrasonic,
                                ) {
                                    let lbl = self
                                        .live_mic
                                        .start_simulated_stream(self.mic_window_seconds, true);
                                    self.status_banner = format!("Using {lbl} ({e})");
                                } else {
                                    self.status_banner = "Hardware live microphone streaming...".to_string();
                                }
                            }
                            if ui
                                .button("Sim Stream")
                                .on_hover_text("Stream synthetic 192 kHz nocturnal bat/bird audio into the rolling live buffer")
                                .clicked()
                            {
                                self.last_live_refresh = Instant::now();
                                let lbl = self
                                    .live_mic
                                    .start_simulated_stream(self.mic_window_seconds, true);
                                self.status_banner = format!("Streaming {lbl}");
                            }
                        } else if ui
                            .button("Freeze & Stop Mic")
                            .on_hover_text("Freeze the rolling capture buffer into a static recording and run full DSP extraction")
                            .clicked()
                        {
                            if let Some(rec) = self.live_mic.freeze_to_recording() {
                                self.live_mic.stop();
                                self.raw_recording = rec;
                                self.current_source_path = None;
                                self.current_preset = None;
                                self.recompute_full_pipeline(true);
                                self.sync_guano_draft();
                            }
                        }
                    });

                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.file_path_input)
                                .desired_width(142.0)
                                .hint_text("WAV or .zc file path"),
                        )
                        .on_hover_text("Path to a .wav (8-500 kHz) or Anabat .zc/.zcf recording");
                        if ui
                            .button("Browse...")
                            .on_hover_text("Choose a .wav or Anabat .zc/.zcf file from disk")
                            .clicked()
                        {
                            if let Some(path) = rfd::FileDialog::new()
                                .add_filter("Bioacoustic Audio", &["wav", "WAV", "zc", "ZCF", "zcf"])
                                .pick_file()
                            {
                                self.file_path_input = path.display().to_string();
                                self.load_external_path(&path);
                            }
                        }
                        if ui
                            .button("Load")
                            .on_hover_text("Load the recording path entered in the text box")
                            .clicked()
                            && !self.file_path_input.trim().is_empty()
                        {
                            let p = PathBuf::from(self.file_path_input.trim());
                            self.load_external_path(&p);
                        }
                    });
                    ui.small(format!(
                        "Encoding: {} | Peak: {:.1} dBFS | RMS: {:.1} dBFS",
                        self.raw_recording.encoding.label(),
                        self.raw_recording.peak_dbfs(),
                        self.raw_recording.rms_dbfs()
                    ));

                    ui.separator();
                    ui.strong("STFT Spectrogram Engine");
                    let mut dsp_changed = false;
                    ui.horizontal_wrapped(|ui| {
                        ui.small("Presets:");
                        if ui
                            .small_button("Bat FM 512/64")
                            .on_hover_text("High time-resolution 512-pt Blackman-Harris STFT (64-samp hop) for steep FM bat sweeps")
                            .clicked()
                        {
                            self.stft_cfg.fft_size = 512;
                            self.stft_cfg.hop_size = 64;
                            self.stft_cfg.window = WindowFunction::BlackmanHarris4;
                            self.detector_cfg.mode = DetectionMode::BatUltrasonicOnly;
                            dsp_changed = true;
                        }
                        if ui
                            .small_button("Bat CF 2048/128")
                            .on_hover_text("High frequency-resolution 2048-pt Blackman-Harris STFT (128-samp hop) for CF/FM-CF-FM calls")
                            .clicked()
                        {
                            self.stft_cfg.fft_size = 2048;
                            self.stft_cfg.hop_size = 128;
                            self.stft_cfg.window = WindowFunction::BlackmanHarris4;
                            self.detector_cfg.mode = DetectionMode::BatUltrasonicOnly;
                            dsp_changed = true;
                        }
                        if ui
                            .small_button("Avian NFC 1024/256")
                            .on_hover_text("Balanced 1024-pt Hann STFT (256-samp hop) tuned for audible nocturnal flight calls & song")
                            .clicked()
                        {
                            self.stft_cfg.fft_size = 1024;
                            self.stft_cfg.hop_size = 256;
                            self.stft_cfg.window = WindowFunction::Hann;
                            self.detector_cfg.mode = DetectionMode::BirdAudibleOnly;
                            dsp_changed = true;
                        }
                    });

                    egui::ComboBox::from_label("FFT Size")
                        .selected_text(format!("{} pts", self.stft_cfg.fft_size))
                        .show_ui(ui, |ui| {
                            for sz in [256usize, 512, 1024, 2048, 4096] {
                                if ui
                                    .selectable_value(
                                        &mut self.stft_cfg.fft_size,
                                        sz,
                                        format!("{sz} pts"),
                                    )
                                    .changed()
                                {
                                    dsp_changed = true;
                                }
                            }
                        })
                        .response
                        .on_hover_text("STFT window length N: larger FFT sharpens frequency resolution at the expense of temporal resolution");

                    egui::ComboBox::from_label("Hop Step")
                        .selected_text(format!("{} samp", self.stft_cfg.hop_size))
                        .show_ui(ui, |ui| {
                            for hop in [64usize, 128, 256, 512] {
                                if ui
                                    .selectable_value(
                                        &mut self.stft_cfg.hop_size,
                                        hop,
                                        format!("{hop} samp"),
                                    )
                                    .changed()
                                {
                                    dsp_changed = true;
                                }
                            }
                        })
                        .response
                        .on_hover_text("Samples advanced per STFT frame; smaller hop yields finer time-domain tracking of FM sweeps");

                    egui::ComboBox::from_label("Window")
                        .selected_text(self.stft_cfg.window.label())
                        .show_ui(ui, |ui| {
                            for w in WindowFunction::ALL {
                                if ui
                                    .selectable_value(&mut self.stft_cfg.window, w, w.label())
                                    .changed()
                                {
                                    dsp_changed = true;
                                }
                            }
                        })
                        .response
                        .on_hover_text("Spectral taper applied before FFT to control mainlobe width vs. sidelobe leakage");

                    if ui
                        .checkbox(
                            &mut self.stft_cfg.subtract_median_noise_floor,
                            "Median Per-Bin Spectral Denoising",
                        )
                        .on_hover_text("Subtract per-frequency-bin temporal median energy to suppress stationary wind, insect, or electronics noise")
                        .changed()
                    {
                        dsp_changed = true;
                    }

                    ui.separator();
                    ui.strong("Zero-Phase Butterworth Filter");
                    let nyq_khz = (self.raw_recording.nyquist_hz() * 0.001).max(1.0);
                    if ui
                        .checkbox(&mut self.apply_bandpass, "Enable 4th-Order Zero-Phase Bandpass")
                        .on_hover_text("Forward-backward SOS Butterworth filter preserving zero phase distortion across call contours")
                        .changed()
                    {
                        dsp_changed = true;
                    }
                    if self.apply_bandpass {
                        if ui
                            .add(
                                egui::Slider::new(&mut self.bandpass_low_khz, 0.2..=(nyq_khz * 0.9))
                                    .text("High-Pass (kHz)"),
                            )
                            .on_hover_text("Lower cutoff frequency for the zero-phase bandpass filter")
                            .changed()
                        {
                            dsp_changed = true;
                        }
                        if ui
                            .add(
                                egui::Slider::new(
                                    &mut self.bandpass_high_khz,
                                    (self.bandpass_low_khz + 0.5)..=(nyq_khz * 0.98),
                                )
                                .text("Low-Pass (kHz)"),
                            )
                            .on_hover_text("Upper cutoff frequency for the zero-phase bandpass filter")
                            .changed()
                        {
                            dsp_changed = true;
                        }
                    }

                    ui.separator();
                    ui.strong("Detector & MFCC/UMAP Clustering");
                    egui::ComboBox::from_label("Taxon Band")
                        .selected_text(self.detector_cfg.mode.label())
                        .show_ui(ui, |ui| {
                            for m in DetectionMode::ALL {
                                if ui
                                    .selectable_value(&mut self.detector_cfg.mode, m, m.label())
                                    .changed()
                                {
                                    dsp_changed = true;
                                }
                            }
                        })
                        .response
                        .on_hover_text("Restrict detector search to Ultrasonic Bat, Audible Bird, or Dual Auto-Wideband regimes");
                    if ui
                        .add(
                            egui::Slider::new(&mut self.detector_cfg.snr_threshold_db, 6.0..=28.0)
                                .text("Trigger SNR (dB)"),
                        )
                        .on_hover_text("Minimum SNR above per-band noise floor required to segment a call event")
                        .changed()
                    {
                        dsp_changed = true;
                    }
                    if ui
                        .add(
                            egui::Slider::new(&mut self.detector_cfg.min_duration_ms, 0.8..=80.0)
                                .text("Min Duration (ms)"),
                        )
                        .on_hover_text("Discard transient clicks shorter than this duration threshold")
                        .changed()
                    {
                        dsp_changed = true;
                    }

                    if dsp_changed {
                        self.recompute_full_pipeline(false);
                    }

                    ui.separator();
                    ui.strong("Viewport & Overlays");
                    let dur_s = self.raw_recording.duration_s().max(0.05);
                    let mut view_changed = false;
                    view_changed |= ui
                        .add(
                            egui::Slider::new(&mut self.view_start_s, 0.0..=(dur_s * 0.95))
                                .text("Start (s)"),
                        )
                        .on_hover_text("Start time of the visible spectrogram and waveform window")
                        .changed();
                    view_changed |= ui
                        .add(
                            egui::Slider::new(
                                &mut self.view_end_s,
                                (self.view_start_s + 0.02)..=dur_s,
                            )
                            .text("End (s)"),
                        )
                        .on_hover_text("End time of the visible spectrogram and waveform window")
                        .changed();
                    view_changed |= ui
                        .add(
                            egui::Slider::new(&mut self.freq_min_khz, 0.0..=(nyq_khz * 0.85))
                                .text("Min Freq (kHz)"),
                        )
                        .on_hover_text("Lower frequency bound of the spectrogram display and spectrum slice")
                        .changed();
                    view_changed |= ui
                        .add(
                            egui::Slider::new(
                                &mut self.freq_max_khz,
                                (self.freq_min_khz + 1.0)..=nyq_khz,
                            )
                            .text("Max Freq (kHz)"),
                        )
                        .on_hover_text("Upper frequency bound of the spectrogram display and spectrum slice")
                        .changed();
                    view_changed |= ui
                        .add(
                            egui::Slider::new(&mut self.dynamic_range_db, 30.0..=96.0)
                                .text("Dyn Range (dB)"),
                        )
                        .on_hover_text("Spectrogram color contrast span in decibels below ceiling")
                        .changed();
                    view_changed |= ui
                        .add(
                            egui::Slider::new(&mut self.gain_offset_db, -24.0..=24.0)
                                .text("Gain Offset (dB)"),
                        )
                        .on_hover_text("Display brightness offset applied to spectrogram magnitude in dBFS")
                        .changed();

                    if view_changed {
                        self.spec_dirty = true;
                    }
                    if ui
                        .checkbox(&mut self.log_freq_axis, "Logarithmic Frequency Axis (Log-kHz)")
                        .on_hover_text("Plot spectrogram frequency on a logarithmic kHz scale (0.25 kHz floor) to resolve low-frequency avian harmonics alongside bat ultrasound")
                        .changed()
                    {
                        self.spec_dirty = true;
                    }

                    ui.checkbox(&mut self.show_call_boxes, "Show Bounding Boxes & Cluster/Taxon Tags")
                        .on_hover_text("Draw time-frequency bounding boxes, species auto-IDs, and MFCC cluster badges over detections");
                    ui.checkbox(&mut self.show_ridge_overlay, "Show Fundamental Peak Ridge")
                        .on_hover_text("Overlay tracked fundamental frequency contour (f0) across each detected call");
                    ui.checkbox(
                        &mut self.show_harmonics_overlay,
                        "Show Harmonic Stack Overtones (2f0..5f0)",
                    )
                    .on_hover_text("Overlay integer harmonic overtone ridges (2f0..5f0) tracked via subharmonic summation");
                    ui.checkbox(&mut self.show_zc_overlay, "Overlay Anabat Zero-Crossing Dots")
                        .on_hover_text("Plot zero-crossing instantaneous frequency dots on top of the full-spectrum spectrogram");
                    ui.checkbox(&mut self.show_tkeo_overlay, "Show Teager-Kaiser Energy on Waveform")
                        .on_hover_text("Overlay instantaneous Teager-Kaiser Energy Operator envelope on the waveform pane");
                });
            });
    }

    fn render_right_inspector_panel(&mut self, ctx: &egui::Context) {
        egui::SidePanel::right("sonowing_right_inspector")
            .resizable(true)
            .default_width(335.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.strong("Power Spectrum Slice @ Cursor");
                    let t_cur = self.spectrogram.frame_time_s(self.cursor_frame);
                    let f_pk = self
                        .spectrogram
                        .frame_peak_freq_hz
                        .get(self.cursor_frame)
                        .copied()
                        .unwrap_or(0.0);
                    ui.small(format!(
                        "Frame #{} ({:.4} s) | Peak {:.2} kHz ({:.1} dBFS)",
                        self.cursor_frame,
                        t_cur,
                        f_pk * 0.001,
                        self.spectrogram
                            .frame_peak_dbfs
                            .get(self.cursor_frame)
                            .copied()
                            .unwrap_or(-96.0)
                    ));

                    let (slice_rect, _) =
                        ui.allocate_exact_size(Vec2::new(ui.available_width(), 110.0), Sense::hover());
                    self.paint_spectrum_slice(ui.painter_at(slice_rect), slice_rect);

                    ui.separator();
                    ui.strong("Call Morphometrics, Harmonics & Cluster");

                    if let Some(sel_idx) = self.selected_call_idx {
                        if let Some(ev) = self.detected_calls.get(sel_idx).cloned() {
                            let cl_tag = self
                                .cluster_report
                                .points
                                .get(sel_idx)
                                .map(|p| format!("Cluster C{} (s={:.2})", p.cluster_id + 1, p.silhouette))
                                .unwrap_or_else(|| "Cluster C1".to_string());

                            ui.label(
                                egui::RichText::new(format!(
                                    "Call #{} — {} | {}",
                                    ev.id,
                                    ev.phase.label(),
                                    cl_tag
                                ))
                                .strong()
                                .color(Color32::from_rgb(245, 209, 110)),
                            );

                            egui::Grid::new("morpho_kv_grid")
                                .num_columns(2)
                                .striped(true)
                                .show(ui, |ui| {
                                    ui.label("Window / Duration:");
                                    ui.label(format!(
                                        "{:.3}-{:.3} s ({:.2} ms)",
                                        ev.begin_time_s, ev.end_time_s, ev.duration_ms
                                    ));
                                    ui.end_row();

                                    ui.label("Fmax / Fmin / BW:");
                                    ui.label(format!(
                                        "{:.2} / {:.2} / {:.2} kHz",
                                        ev.f_max_khz, ev.f_min_khz, ev.bandwidth_khz
                                    ));
                                    ui.end_row();

                                    ui.label("Fc (Char) / Fk (Knee):");
                                    ui.label(format!(
                                        "{:.2} kHz / {:.2} kHz",
                                        ev.f_char_khz, ev.f_knee_khz
                                    ));
                                    ui.end_row();

                                    ui.label("Slopes (Init / Sc):");
                                    ui.label(format!(
                                        "{:.2} / {:.2} kHz/ms",
                                        ev.slope_init_khz_per_ms, ev.slope_char_khz_per_ms
                                    ));
                                    ui.end_row();

                                    if let Some(hp) = self.harmonic_profiles.get(sel_idx) {
                                        ui.label("Tracked f0 / Dom h*:");
                                        ui.label(format!(
                                            "{:.2} kHz / h{} ({} active)",
                                            hp.fundamental_f0_khz,
                                            hp.dominant_harmonic_order,
                                            hp.active_harmonic_count
                                        ));
                                        ui.end_row();

                                        ui.label("Harmonic HNR / Inharm:");
                                        ui.label(format!(
                                            "{:+.1} dB / {:.2}%",
                                            hp.hnr_db, hp.inharmonicity_pct
                                        ));
                                        ui.end_row();
                                    }
                                });

                            if let Some(hp) = self.harmonic_profiles.get(sel_idx) {
                                ui.add_space(4.0);
                                ui.small("Harmonic Stack Profile (h1=f0 .. h5=5f0):");
                                for (h_idx, &rel_db) in hp.relative_harmonic_db.iter().enumerate() {
                                    let unit = ((rel_db + 36.0) / 36.0).clamp(0.0, 1.0);
                                    ui.horizontal(|ui| {
                                        ui.monospace(format!("h{}", h_idx + 1));
                                        ui.add(
                                            egui::ProgressBar::new(unit)
                                                .desired_width(180.0)
                                                .text(format!("{rel_db:+.1} dB")),
                                        );
                                    });
                                }
                            }

                            ui.add_space(5.0);
                            ui.strong("Top Taxonomic Likelihood Matches:");
                            for m in &ev.top_matches {
                                ui.horizontal(|ui| {
                                    let pct = (m.probability * 100.0) as f32;
                                    ui.monospace(format!("{:<4} {:>5.1}%", m.code, pct));
                                    ui.label(&m.common_name);
                                });
                            }

                            if let Some(ref couplet) = ev.ambiguity_couplet {
                                ui.colored_label(
                                    Color32::from_rgb(255, 178, 92),
                                    format!("Sympatric Couplet Advisory: {couplet}"),
                                );
                            }

                            let mut cur_manual = ev
                                .manual_vetted_code
                                .clone()
                                .unwrap_or_else(|| "AUTO".to_string());
                            egui::ComboBox::from_label("Manual Vetting")
                                .selected_text(&cur_manual)
                                .show_ui(ui, |ui| {
                                    if ui
                                        .selectable_value(
                                            &mut cur_manual,
                                            "AUTO".to_string(),
                                            "AUTO (Classifier Top-1)",
                                        )
                                        .changed()
                                    {
                                        self.detected_calls[sel_idx].manual_vetted_code = None;
                                    }
                                    for sp in reference_species_catalog()
                                        .iter()
                                        .filter(|p| p.domain == ev.domain)
                                    {
                                        let lbl = format!("{} — {}", sp.code, sp.common_name);
                                        if ui
                                            .selectable_value(
                                                &mut cur_manual,
                                                sp.code.to_string(),
                                                lbl,
                                            )
                                            .changed()
                                        {
                                            self.detected_calls[sel_idx].manual_vetted_code =
                                                Some(sp.code.to_string());
                                        }
                                    }
                                });
                        }
                    } else {
                        ui.label("No call event selected or above SNR trigger threshold.");
                    }
                });
            });
    }

    fn render_status_footer(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::bottom("sonowing_status_footer")
            .exact_height(26.0)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |rhs| {
                        if rhs.small_button("About").clicked() {
                            self.show_about_modal = true;
                        }
                        rhs.separator();
                        rhs.small("Copyright CRV Science Network");
                        rhs.separator();
                        rhs.with_layout(egui::Layout::left_to_right(egui::Align::Center), |lhs| {
                            lhs.add(egui::Label::new(egui::RichText::new(&self.status_banner).small()).truncate());
                        });
                    });
                });
            });
    }

    fn render_bottom_dock(&mut self, ctx: &egui::Context) {
        let tab_id = egui::Id::new("sonowing_bottom_tab_v11");
        let mut active_tab = ctx
            .data_mut(|d| d.get_temp::<BottomDockTab>(tab_id))
            .unwrap_or(BottomDockTab::CallsTable);

        egui::TopBottomPanel::bottom("sonowing_bottom_dock")
            .resizable(true)
            .default_height(235.0)
            .show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.selectable_value(
                        &mut active_tab,
                        BottomDockTab::CallsTable,
                        format!("Detected Calls ({})", self.detected_calls.len()),
                    );
                    ui.selectable_value(
                        &mut active_tab,
                        BottomDockTab::MfccUmapClusters,
                        format!(
                            "MFCC & UMAP Clusters (K*={}, Sil={:.2})",
                            self.cluster_report.optimal_k, self.cluster_report.global_silhouette
                        ),
                    );
                    ui.selectable_value(
                        &mut active_tab,
                        BottomDockTab::ZeroCrossingTrace,
                        format!("Anabat ZC ({} dots)", self.zc_dots.len()),
                    );
                    ui.selectable_value(
                        &mut active_tab,
                        BottomDockTab::SoundscapeIndices,
                        "Soundscape Indices (6)",
                    );
                    ui.selectable_value(
                        &mut active_tab,
                        BottomDockTab::GuanoMetadata,
                        "GUANO v1.0",
                    );
                    ui.selectable_value(
                        &mut active_tab,
                        BottomDockTab::AuditionAndExport,
                        "Auditioning & Exports",
                    );
                });
                ui.separator();

                match active_tab {
                    BottomDockTab::CallsTable => self.render_calls_table_tab(ui),
                    BottomDockTab::MfccUmapClusters => self.render_mfcc_umap_tab(ui),
                    BottomDockTab::ZeroCrossingTrace => self.render_zc_trace_tab(ui),
                    BottomDockTab::SoundscapeIndices => self.render_soundscape_tab(ui),
                    BottomDockTab::GuanoMetadata => self.render_guano_editor_tab(ui),
                    BottomDockTab::AuditionAndExport => self.render_audition_export_tab(ui),
                }
            });

        ctx.data_mut(|d| d.insert_temp(tab_id, active_tab));
    }

    fn render_calls_table_tab(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            egui::Grid::new("detected_calls_dock_grid")
                .striped(true)
                .num_columns(12)
                .spacing([10.0, 4.0])
                .show(ui, |ui| {
                    for h in [
                        "#",
                        "Cluster",
                        "Domain",
                        "Begin (s)",
                        "Dur (ms)",
                        "Fc (kHz)",
                        "f0 / Harm",
                        "HNR (dB)",
                        "IPI (ms)",
                        "Phase",
                        "Taxon ID",
                        "Conf",
                    ] {
                        ui.strong(h);
                    }
                    ui.end_row();

                    let mut clicked_idx: Option<usize> = None;
                    for (idx, ev) in self.detected_calls.iter().enumerate() {
                        let is_sel = self.selected_call_idx == Some(idx);
                        if ui
                            .selectable_label(is_sel, format!("#{}", ev.id))
                            .clicked()
                        {
                            clicked_idx = Some(idx);
                        }
                        let cid = self
                            .cluster_report
                            .points
                            .get(idx)
                            .map(|p| p.cluster_id)
                            .unwrap_or(0);
                        ui.colored_label(
                            CLUSTER_COLORS[cid % CLUSTER_COLORS.len()],
                            format!("C{}", cid + 1),
                        );
                        ui.label(match ev.domain {
                            TaxonDomain::BatChiroptera => "Bat",
                            TaxonDomain::BirdAves => "Bird",
                        });
                        ui.monospace(format!("{:.4}", ev.begin_time_s));
                        ui.monospace(format!("{:.2}", ev.duration_ms));
                        ui.monospace(format!("{:.2}", ev.f_char_khz));
                        if let Some(hp) = self.harmonic_profiles.get(idx) {
                            ui.monospace(format!(
                                "{:.1} (h{}*{})",
                                hp.fundamental_f0_khz,
                                hp.dominant_harmonic_order,
                                hp.active_harmonic_count
                            ));
                            ui.monospace(format!("{:+.1}", hp.hnr_db));
                        } else {
                            ui.label("-");
                            ui.label("-");
                        }
                        ui.monospace(
                            ev.ipi_ms
                                .map(|v| format!("{v:.1}"))
                                .unwrap_or_else(|| "-".to_string()),
                        );
                        ui.label(ev.phase.label());
                        ui.strong(ev.primary_code());
                        ui.monospace(format!("{:.0}%", ev.primary_confidence() * 100.0));
                        ui.end_row();
                    }

                    if let Some(ci) = clicked_idx {
                        self.selected_call_idx = Some(ci);
                        let mid = 0.5
                            * (self.detected_calls[ci].begin_time_s
                                + self.detected_calls[ci].end_time_s);
                        self.cursor_frame = self.time_to_frame(mid);
                    }
                });
        });
    }

    fn render_mfcc_umap_tab(&mut self, ui: &mut egui::Ui) {
        let mut recluster = false;
        ui.horizontal(|ui| {
            ui.label("Cluster Mode:");
            for mode in [
                ClusterCountMode::AutoSilhouette,
                ClusterCountMode::Fixed(2),
                ClusterCountMode::Fixed(3),
                ClusterCountMode::Fixed(4),
                ClusterCountMode::Fixed(5),
            ] {
                let lbl = match mode {
                    ClusterCountMode::AutoSilhouette => "Auto K*".to_string(),
                    ClusterCountMode::Fixed(k) => format!("K={k}"),
                };
                if ui
                    .selectable_value(&mut self.cluster_cfg.k_mode, mode, lbl)
                    .changed()
                {
                    recluster = true;
                }
            }
            if ui
                .add(
                    egui::Slider::new(&mut self.cluster_cfg.umap_n_neighbors, 2..=12)
                        .text("k-NN"),
                )
                .changed()
            {
                recluster = true;
            }
            if ui
                .add(
                    egui::Slider::new(&mut self.cluster_cfg.umap_min_dist, 0.04..=0.50)
                        .text("min_dist"),
                )
                .changed()
            {
                recluster = true;
            }
        });
        if recluster {
            self.cluster_report = analyze_repertoire_clusters(
                &self.detected_calls,
                &self.spectrogram,
                self.cluster_cfg,
            );
        }

        ui.columns(2, |cols| {
            let avail_h = cols[0].available_height().max(130.0);
            let (scatter_rect, resp) = cols[0].allocate_exact_size(
                Vec2::new(cols[0].available_width(), avail_h),
                Sense::click(),
            );
            let painter = cols[0].painter_at(scatter_rect);
            painter.rect_filled(
                scatter_rect,
                CornerRadius::same(4),
                Color32::from_rgb(10, 14, 22),
            );
            painter.rect_stroke(
                scatter_rect,
                CornerRadius::same(4),
                Stroke::new(1.0_f32, Color32::from_rgb(46, 58, 78)),
                StrokeKind::Inside,
            );

            // Axes crosshairs & UMAP labels
            painter.line_segment(
                [
                    Pos2::new(scatter_rect.left(), scatter_rect.center().y),
                    Pos2::new(scatter_rect.right(), scatter_rect.center().y),
                ],
                Stroke::new(0.8_f32, Color32::from_rgb(30, 40, 56)),
            );
            painter.line_segment(
                [
                    Pos2::new(scatter_rect.center().x, scatter_rect.top()),
                    Pos2::new(scatter_rect.center().x, scatter_rect.bottom()),
                ],
                Stroke::new(0.8_f32, Color32::from_rgb(30, 40, 56)),
            );
            let axis_col = Color32::from_rgb(138, 156, 182);
            painter.text(
                Pos2::new(scatter_rect.right() - 6.0, scatter_rect.center().y - 4.0),
                egui::Align2::RIGHT_BOTTOM,
                "UMAP-1",
                FontId::monospace(9.5),
                axis_col,
            );
            painter.text(
                Pos2::new(scatter_rect.center().x + 6.0, scatter_rect.top() + 5.0),
                egui::Align2::LEFT_TOP,
                "UMAP-2",
                FontId::monospace(9.5),
                axis_col,
            );

            let hover_pos = resp.hover_pos();
            let mut best_hover_dist = 12.0_f32;
            let mut hovered_tip: Option<String> = None;
            let mut clicked_call: Option<usize> = None;
            for pt in &self.cluster_report.points {
                let px = scatter_rect.center().x + (pt.umap_x as f32) * scatter_rect.width() * 0.44;
                let py =
                    scatter_rect.center().y - (pt.umap_y as f32) * scatter_rect.height() * 0.42;
                let pos = Pos2::new(px, py);
                let col = CLUSTER_COLORS[pt.cluster_id % CLUSTER_COLORS.len()];
                let is_sel = self.selected_call_idx == Some(pt.call_index);
                painter.circle_filled(pos, if is_sel { 6.0 } else { 4.2 }, col);
                if is_sel {
                    painter.circle_stroke(pos, 8.0, Stroke::new(1.6_f32, Color32::WHITE));
                }
                painter.text(
                    Pos2::new(pos.x + 6.0, pos.y - 6.0),
                    egui::Align2::LEFT_BOTTOM,
                    format!("#{} {}", pt.call_id, pt.species_code),
                    FontId::monospace(9.5),
                    col,
                );

                if let Some(hpos) = hover_pos {
                    let d = hpos.distance(pos);
                    if d <= best_hover_dist {
                        best_hover_dist = d;
                        let metrics = self
                            .detected_calls
                            .get(pt.call_index)
                            .map(|ev| {
                                format!(
                                    " | Fc {:.2} kHz ({:.1} ms)",
                                    ev.f_char_khz, ev.duration_ms
                                )
                            })
                            .unwrap_or_default();
                        hovered_tip = Some(format!(
                            "Call #{} {} [C{}]{metrics}\nUMAP ({:+.3}, {:+.3}) | Silhouette {:+.3}\nClick to focus call on spectrogram",
                            pt.call_id,
                            pt.species_code,
                            pt.cluster_id + 1,
                            pt.umap_x,
                            pt.umap_y,
                            pt.silhouette
                        ));
                    }
                }

                if resp.clicked() {
                    if let Some(cpos) = resp.interact_pointer_pos() {
                        if cpos.distance(pos) <= 12.0 {
                            clicked_call = Some(pt.call_index);
                        }
                    }
                }
            }
            if let Some(tip) = hovered_tip {
                resp.clone().on_hover_text(tip);
            }
            if let Some(ci) = clicked_call {
                self.selected_call_idx = Some(ci);
                let mid = 0.5
                    * (self.detected_calls[ci].begin_time_s + self.detected_calls[ci].end_time_s);
                self.cursor_frame = self.time_to_frame(mid);
            }

            cols[1].strong(format!(
                "Unsupervised Repertoire Clusters (Optimal K*={}, Mean Silhouette={:.3})",
                self.cluster_report.optimal_k, self.cluster_report.global_silhouette
            ));
            egui::ScrollArea::vertical().show(&mut cols[1], |ui| {
                egui::Grid::new("umap_cluster_summary_grid")
                    .striped(true)
                    .num_columns(6)
                    .show(ui, |ui| {
                        for h in ["Cluster", "Calls", "Dom Taxon", "Mean Fc", "Mean Dur", "Silhouette"] {
                            ui.strong(h);
                        }
                        ui.end_row();
                        for cl in &self.cluster_report.clusters {
                            let col = CLUSTER_COLORS[cl.cluster_id % CLUSTER_COLORS.len()];
                            ui.colored_label(col, format!("C{}", cl.cluster_id + 1));
                            ui.monospace(format!("{}", cl.member_count));
                            ui.strong(&cl.dominant_species);
                            ui.monospace(format!("{:.2} kHz", cl.mean_fc_khz));
                            ui.monospace(format!("{:.1} ms", cl.mean_dur_ms));
                            ui.monospace(format!("{:+.3}", cl.mean_silhouette));
                            ui.end_row();
                        }
                    });
            });
        });
    }

    fn render_zc_trace_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label("Virtual Anabat Frequency Divider:");
            for div in [4u8, 8, 16] {
                if ui
                    .selectable_value(&mut self.zc_division_ratio, div, format!("1/{div}"))
                    .changed()
                {
                    self.recompute_full_pipeline(false);
                }
            }
            ui.small("Green dots = shallow QCF body | Cyan = FM sweep | Coral = steep terminal buzz");
        });
        let (rect, _) = ui.allocate_exact_size(
            Vec2::new(ui.available_width(), ui.available_height()),
            Sense::hover(),
        );
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(10, 14, 20));
        painter.rect_stroke(
            rect,
            CornerRadius::same(4),
            Stroke::new(1.0_f32, Color32::from_rgb(48, 60, 78)),
            StrokeKind::Inside,
        );

        let t_span = (self.view_end_s - self.view_start_s).max(1e-4);
        let f_span = (self.freq_max_khz - self.freq_min_khz).max(0.5);
        for d in &self.zc_dots {
            if d.time_s < self.view_start_s || d.time_s > self.view_end_s {
                continue;
            }
            let fk = d.freq_hz * 0.001;
            if fk < self.freq_min_khz || fk > self.freq_max_khz {
                continue;
            }
            let x = rect.left() + ((d.time_s - self.view_start_s) / t_span) as f32 * rect.width();
            let y = rect.bottom() - ((fk - self.freq_min_khz) / f_span) as f32 * rect.height();
            let col = if d.slope_khz_per_ms.abs() < 1.2 {
                Color32::from_rgb(104, 232, 138)
            } else if d.slope_khz_per_ms.abs() < 5.0 {
                Color32::from_rgb(92, 204, 248)
            } else {
                Color32::from_rgb(255, 118, 136)
            };
            painter.circle_filled(Pos2::new(x, y), 2.1, col);
        }
    }

    fn render_soundscape_tab(&mut self, ui: &mut egui::Ui) {
        let idx = &self.soundscape_indices;
        let bouts = analyze_call_bouts(&self.detected_calls, 350.0);
        let budget = compute_acoustic_band_budget(&self.spectrogram);
        let guild = compute_guild_biodiversity(
            &self.detected_calls,
            &self.harmonic_profiles,
            &self.cluster_report,
            self.raw_recording.duration_s(),
        );
        let atmo_cond = AtmosphericAcousticConditions {
            min_detection_snr_db: self.detector_cfg.snr_threshold_db as f64,
            ..Default::default()
        };
        let atmo = compute_atmospheric_detection_summary(&self.detected_calls, &atmo_cond);
        let kin = compute_echolocation_kinematics(&self.detected_calls, &atmo_cond);
        let niche = compute_acoustic_niche_partitioning(&self.detected_calls);
        let sonar = compute_prey_sonar_audit(&self.detected_calls, &atmo_cond);
        let mut export_json_clicked = false;
        let mut export_atmo_clicked = false;
        let mut export_kin_clicked = false;
        let mut export_niche_clicked = false;
        let mut export_sonar_clicked = false;
        let mut export_bundle_clicked = false;
        ui.columns(2, |cols| {
            egui::Grid::new("eco_indices_grid")
                .striped(true)
                .num_columns(3)
                .show(&mut cols[0], |ui| {
                    ui.strong("Index");
                    ui.strong("Value");
                    ui.strong("Ecological Interpretation");
                    ui.end_row();

                    ui.label("ACI (Pieretti 2011)");
                    ui.monospace(format!("{:.2}", idx.aci));
                    ui.small("Temporal intensity modulation across STFT bins");
                    ui.end_row();

                    ui.label("NDSI (Kasten 2012)");
                    ui.monospace(format!("{:+.4}", idx.ndsi));
                    ui.small("-1.0 Anthrophony (0.5-2 kHz) .. +1.0 Biophony");
                    ui.end_row();

                    ui.label("BIO (Boelman 2007)");
                    ui.monospace(format!("{:.2}", idx.bio_index));
                    ui.small("Spectral dB*kHz area above quietest band floor");
                    ui.end_row();

                    ui.label("ADI / AEI (Villanueva-Rivera)");
                    ui.monospace(format!("{:.3} / {:.3}", idx.adi, idx.aei));
                    ui.small("Shannon band diversity / Gini spectral unevenness");
                    ui.end_row();

                    ui.label("Entropy H = Ht * Hf (Sueur)");
                    ui.monospace(format!(
                        "{:.4} ({:.3}*{:.3})",
                        idx.total_entropy_h, idx.temporal_entropy_ht, idx.spectral_entropy_hf
                    ));
                    ui.small("Combined temporal & spectral Shannon dispersion");
                    ui.end_row();

                    ui.label("Ultrasonic Share (>16 kHz)");
                    ui.monospace(format!("{:.1}%", idx.ultrasonic_energy_fraction * 100.0));
                    ui.small("Chiropteran high-frequency power proportion");
                    ui.end_row();

                    ui.label("Bout Rhythm & Buzzes");
                    let buzz_bouts = bouts.iter().filter(|b| b.has_feeding_buzz).count();
                    let mean_cv = bouts
                        .iter()
                        .filter_map(|b| b.ipi_cv)
                        .collect::<Vec<_>>();
                    let cv_txt = if mean_cv.is_empty() {
                        "—".to_string()
                    } else {
                        format!("{:.2}", mean_cv.iter().sum::<f64>() / mean_cv.len() as f64)
                    };
                    ui.monospace(format!("{} bouts ({} buzz, CV {})", bouts.len(), buzz_bouts, cv_txt));
                    ui.small("Call-sequence bouts (<=350ms gap), buzzes & IPI CV");
                    ui.end_row();

                    ui.label("Guild Diversity (S / H' / J')");
                    ui.monospace(format!(
                        "S={} ({}B/{}A) H'={:.2} J'={:.2}",
                        guild.total_species_richness,
                        guild.bat_species_richness,
                        guild.bird_species_richness,
                        guild.shannon_diversity_h,
                        guild.pielou_evenness_j
                    ));
                    ui.small("Species richness, Shannon H', and Pielou evenness J'");
                    ui.end_row();

                    ui.label("Rate / Overtone>=2f0 / UMAP");
                    ui.monospace(format!(
                        "{:.0}/min | {:.0}% >=2f0 | HNR {:+.1}dB | d={:.2}",
                        guild.calls_per_minute,
                        guild.overtone_dominant_share * 100.0,
                        guild.mean_hnr_db,
                        guild.mean_intercluster_umap_dist
                    ));
                    ui.small("Pass call rate, overtone-dominant share, HNR, cluster sep");
                    ui.end_row();

                    ui.label("ISO 9613-1 Range (20C/60%)");
                    ui.monospace(format!(
                        "mean {:.1}m ({:.1}-{:.1}m) | a40k={:.2} dB/m",
                        atmo.mean_detection_range_m,
                        atmo.min_detection_range_m,
                        atmo.max_detection_range_m,
                        atmo.attenuation_40khz_db_per_m
                    ));
                    ui.small("Ultrasonic molecular absorption & active-space radius");
                    ui.end_row();

                    ui.label("Clutter & OFW Kinematics");
                    let ofw_txt = kin
                        .mean_overlap_free_window_m
                        .map(|v| format!("{v:.1}m"))
                        .unwrap_or_else(|| "n/a".to_string());
                    ui.monospace(format!(
                        "Ov {:.2}m | OFW {} | {:.2} kHz/(m/s) | {}",
                        kin.mean_overlap_distance_m,
                        ofw_txt,
                        kin.mean_doppler_sensitivity_khz_per_mps,
                        kin.dominant_foraging_guild
                    ));
                    ui.small("Schnitzler-Kalko overlap zone, OFW & Doppler guild");
                    ui.end_row();

                    ui.label("Acoustic Niche (Pianka O_jk)");
                    ui.monospace(format!(
                        "O={:.2} | Part {:.2} | TBP {:.1} | JAR {}",
                        niche.mean_pianka_overlap,
                        niche.spectral_partitioning_index,
                        niche.mean_time_bandwidth_product,
                        niche.jamming_risk_pairs
                    ));
                    ui.small("Krause niche partitioning, Gabor TBP & JAR pair count");
                    ui.end_row();

                    ui.label("Prey Sonar Horizon (Rayleigh-Mie)");
                    ui.monospace(format!(
                        "2mm {:.1}m | 6mm {:.1}m | 15mm {:.1}m | {:.0}%>Ov",
                        sonar.mean_small_midge_range_m,
                        sonar.mean_medium_moth_range_m,
                        sonar.mean_large_beetle_range_m,
                        sonar.positive_moth_margin_share * 100.0
                    ));
                    ui.small("Two-way sonar detection horizon (midge/moth/beetle) & OFW margin");
                    ui.end_row();
                });

            cols[0].add_space(4.0);
            cols[0].horizontal_wrapped(|ui| {
                ui.small(format!(
                    "Band Budget: Anthro <2k {:.1}% | Avian 2-12k {:.1}% | LowBat 16-60k {:.1}% | HighBat >60k {:.1}%",
                    budget.anthro_lt_2khz_share * 100.0,
                    budget.avian_2_to_12khz_share * 100.0,
                    budget.low_bat_16_to_60khz_share * 100.0,
                    budget.high_bat_gt_60khz_share * 100.0,
                ));
                if ui.small_button("Export Inspection JSON").clicked() {
                    export_json_clicked = true;
                }
                if ui.small_button("Export Atmo CSV").clicked() {
                    export_atmo_clicked = true;
                }
                if ui.small_button("Export Kinematics CSV").clicked() {
                    export_kin_clicked = true;
                }
                if ui.small_button("Export Niche CSV").clicked() {
                    export_niche_clicked = true;
                }
                if ui.small_button("Export Sonar CSV").clicked() {
                    export_sonar_clicked = true;
                }
                if ui.small_button("Export Full Bundle").clicked() {
                    export_bundle_clicked = true;
                }
            });

            cols[1].strong("Spectral Band Occupancy (> -52 dBFS):");
            egui::ScrollArea::vertical().show(&mut cols[1], |ui| {
                for (lbl, occ) in &idx.band_occupancy {
                    ui.horizontal(|ui| {
                        ui.monospace(format!("{lbl:<15}"));
                        ui.add(
                            egui::ProgressBar::new((*occ as f32).clamp(0.0, 1.0))
                                .text(format!("{:.1}%", occ * 100.0)),
                        );
                    });
                }
            });
        });
        if export_bundle_clicked {
            self.export_raven_and_csv(true, true);
            self.export_inspection_json();
        } else if export_atmo_clicked {
            self.export_atmospheric_range_csv();
        } else if export_kin_clicked {
            self.export_echolocation_kinematics_csv();
        } else if export_niche_clicked {
            self.export_acoustic_niche_csv();
        } else if export_sonar_clicked {
            self.export_prey_sonar_csv();
        } else if export_json_clicked {
            self.export_inspection_json();
        }
    }

    fn render_guano_editor_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|bar| {
            bar.strong("GUANO v1.0 Embedded Metadata Editor");
            if bar.button("Apply to Session").clicked() {
                match self.guano_draft.to_guano(self.raw_recording.duration_s()) {
                    Ok(g) => {
                        self.raw_recording.guano = Some(g);
                        self.guano_error = None;
                        self.status_banner =
                            "Applied edited GUANO v1.0 metadata to active session.".to_string();
                    }
                    Err(e) => {
                        self.guano_error = Some(e.clone());
                        self.status_banner = format!("GUANO validation error: {e}");
                    }
                }
            }
            if bar.button("Sync Manual IDs from Vetted Calls").clicked() {
                let mut codes: Vec<String> = Vec::new();
                for ev in &self.detected_calls {
                    let code = ev.primary_code().to_string();
                    if code != "UNID" && !codes.contains(&code) {
                        codes.push(code);
                    }
                }
                self.guano_draft.species_manual_id = codes.join(", ");
                self.guano_error = None;
                self.status_banner =
                    "Synchronized GUANO Species Manual ID from active call detections.".to_string();
            }
            if bar.button("Save WAV with GUANO...").clicked() {
                match self.guano_draft.to_guano(self.raw_recording.duration_s()) {
                    Ok(g) => {
                        self.raw_recording.guano = Some(g.clone());
                        self.guano_error = None;
                        let default_name = if self.raw_recording.source_name.ends_with(".wav") {
                            self.raw_recording.source_name.clone()
                        } else {
                            format!("{}.wav", self.raw_recording.source_name)
                        };
                        if let Some(out_path) = rfd::FileDialog::new()
                            .add_filter("WAV Audio", &["wav"])
                            .set_file_name(&default_name)
                            .save_file()
                        {
                            match write_wav_with_guano(
                                &out_path,
                                &self.raw_recording.samples,
                                self.raw_recording.sample_rate_hz,
                                Some(&g),
                            ) {
                                Ok(()) => {
                                    self.current_source_path = Some(out_path.clone());
                                    self.file_path_input = out_path.display().to_string();
                                    let te_warn = if self.raw_recording.sample_rate_hz <= 50_000
                                        && g.time_expansion.unwrap_or(1) > 1
                                    {
                                        " (Note: header <=50 kHz with TE>1 scales rate on reload)"
                                    } else {
                                        ""
                                    };
                                    self.status_banner = format!(
                                        "Saved WAV with embedded GUANO v1.0 to '{}'{}",
                                        out_path.display(),
                                        te_warn
                                    );
                                }
                                Err(e) => {
                                    self.status_banner = format!("WAV save error: {e}");
                                }
                            }
                        }
                    }
                    Err(e) => {
                        self.guano_error = Some(e.clone());
                        self.status_banner = format!("GUANO validation error: {e}");
                    }
                }
            }
            if bar.button("Save .sonoworkset.json...").clicked() {
                match self.guano_draft.to_guano(self.raw_recording.duration_s()) {
                    Ok(g) => {
                        self.raw_recording.guano = Some(g);
                        self.guano_error = None;
                        let stem = self
                            .raw_recording
                            .source_name
                            .rsplit_once('.')
                            .map(|(s, _)| s)
                            .unwrap_or(&self.raw_recording.source_name);
                        let default_ws = format!("{stem}.sonoworkset.json");
                        if let Some(out_path) = rfd::FileDialog::new()
                            .add_filter("SonoWing Workset", &["sonoworkset.json", "json"])
                            .set_file_name(&default_ws)
                            .save_file()
                        {
                            let payload = self.build_current_workset_payload();
                            match SignedWorksetEnvelope::build(payload)
                                .and_then(|env| env.save_to_file(&out_path))
                            {
                                Ok(()) => {
                                    self.status_banner = format!(
                                        "Saved SHA-256 verified workset '{}'",
                                        out_path.display()
                                    );
                                }
                                Err(e) => {
                                    self.status_banner = format!("Workset save error: {e}");
                                }
                            }
                        }
                    }
                    Err(e) => {
                        self.guano_error = Some(e.clone());
                        self.status_banner = format!("GUANO validation error: {e}");
                    }
                }
            }
        });

        if let Some(ref err) = self.guano_error {
            ui.colored_label(Color32::from_rgb(255, 118, 136), format!("Validation Error: {err}"));
        }

        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.columns(2, |cols| {
                egui::Grid::new("guano_editor_grid_left")
                    .num_columns(2)
                    .spacing([8.0, 4.0])
                    .show(&mut cols[0], |ui| {
                        ui.label("Species Auto ID:");
                        ui.add(egui::TextEdit::singleline(&mut self.guano_draft.species_auto_id).desired_width(210.0));
                        ui.end_row();

                        ui.label("Species Manual ID:");
                        ui.add(egui::TextEdit::singleline(&mut self.guano_draft.species_manual_id).desired_width(210.0));
                        ui.end_row();

                        ui.label("Timestamp (ISO-8601):");
                        ui.add(egui::TextEdit::singleline(&mut self.guano_draft.timestamp).desired_width(210.0));
                        ui.end_row();

                        ui.label("Loc Lat / Lon (deg):");
                        ui.horizontal(|ui| {
                            ui.add(egui::TextEdit::singleline(&mut self.guano_draft.loc_lat).desired_width(98.0).hint_text("Lat"));
                            ui.add(egui::TextEdit::singleline(&mut self.guano_draft.loc_lon).desired_width(98.0).hint_text("Lon"));
                        });
                        ui.end_row();

                        ui.label("Elevation (m):");
                        ui.add(egui::TextEdit::singleline(&mut self.guano_draft.loc_elev_m).desired_width(110.0));
                        ui.end_row();

                        ui.label("Make / Model:");
                        ui.horizontal(|ui| {
                            ui.add(egui::TextEdit::singleline(&mut self.guano_draft.make).desired_width(98.0).hint_text("Make"));
                            ui.add(egui::TextEdit::singleline(&mut self.guano_draft.model).desired_width(98.0).hint_text("Model"));
                        });
                        ui.end_row();

                        ui.label("Firmware Version:");
                        ui.add(egui::TextEdit::singleline(&mut self.guano_draft.firmware_version).desired_width(210.0));
                        ui.end_row();
                    });

                egui::Grid::new("guano_editor_grid_right")
                    .num_columns(2)
                    .spacing([8.0, 4.0])
                    .show(&mut cols[1], |ui| {
                        ui.label("Samplerate (Hz) / TE:");
                        ui.horizontal(|ui| {
                            ui.add(egui::TextEdit::singleline(&mut self.guano_draft.samplerate_hz).desired_width(98.0));
                            ui.add(egui::TextEdit::singleline(&mut self.guano_draft.te_factor).desired_width(54.0).hint_text("TE"));
                        });
                        ui.end_row();

                        ui.label("Temp (C) / Humidity (%):");
                        ui.horizontal(|ui| {
                            ui.add(egui::TextEdit::singleline(&mut self.guano_draft.temp_c).desired_width(98.0).hint_text("C"));
                            ui.add(egui::TextEdit::singleline(&mut self.guano_draft.humidity_pct).desired_width(98.0).hint_text("RH%"));
                        });
                        ui.end_row();

                        ui.label("Field Note:");
                        ui.add(
                            egui::TextEdit::multiline(&mut self.guano_draft.note)
                                .desired_rows(2)
                                .desired_width(240.0),
                        );
                        ui.end_row();

                        ui.label("GUANO|Version Preview:");
                        let preview = self
                            .guano_draft
                            .to_guano(self.raw_recording.duration_s())
                            .map(|g| g.to_guano_text())
                            .unwrap_or_else(|e| format!("(Validation error: {e})"));
                        ui.add(
                            egui::TextEdit::multiline(&mut preview.clone())
                                .font(FontId::monospace(10.0))
                                .desired_rows(3)
                                .desired_width(240.0)
                                .interactive(false),
                        );
                        ui.end_row();
                    });
            });
        });
    }

    fn render_audition_export_tab(&mut self, ui: &mut egui::Ui) {
        ui.columns(2, |cols| {
            cols[0].strong("Live Audible Playback (cpal) & WAV Synthesis (48 kHz)");
            cols[0].horizontal(|ui| {
                ui.add(
                    egui::Slider::new(&mut self.heterodyne_carrier_khz, 12.0..=130.0)
                        .text("Heterodyne (kHz)"),
                );
                ui.add(
                    egui::Slider::new(&mut self.freq_div_ratio, 4..=20).text("Freq Div"),
                );
            });
            cols[0].horizontal_wrapped(|ui| {
                if ui.button("Play 10x").clicked() {
                    self.start_audio_playback(AuditionMode::TimeExpansion10x);
                }
                if ui.button("Play 20x").clicked() {
                    self.start_audio_playback(AuditionMode::TimeExpansion20x);
                }
                if ui.button("Play Het").clicked() {
                    self.start_audio_playback(AuditionMode::Heterodyne {
                        carrier_khz: self.heterodyne_carrier_khz,
                    });
                }
                if ui.button("Play FDiv").clicked() {
                    self.start_audio_playback(AuditionMode::FrequencyDivision {
                        ratio: self.freq_div_ratio,
                    });
                }
                if self.audio_player.is_playing() {
                    let pause_lbl = if self.audio_player.is_paused() {
                        "Resume"
                    } else {
                        "Pause"
                    };
                    if ui.button(pause_lbl).clicked() {
                        self.audio_player.pause_or_resume();
                    }
                    if ui.button("Stop").clicked() {
                        self.audio_player.stop();
                        self.status_banner = "Stopped audio playback.".to_string();
                    }
                }
            });
            cols[0].horizontal_wrapped(|ui| {
                if ui.button("Export 10x Time-Expanded WAV").clicked() {
                    self.export_audible_wav(AuditionMode::TimeExpansion10x);
                }
                if ui.button("Export Heterodyne WAV").clicked() {
                    self.export_audible_wav(AuditionMode::Heterodyne {
                        carrier_khz: self.heterodyne_carrier_khz,
                    });
                }
                if ui.button("Export Freq-Div WAV").clicked() {
                    self.export_audible_wav(AuditionMode::FrequencyDivision {
                        ratio: self.freq_div_ratio,
                    });
                }
            });

            cols[1].strong("Raven Pro Selection Table, NABat CSV, Workset & SQLite WAL");
            cols[1].horizontal(|ui| {
                ui.label("Output Folder:");
                ui.add(egui::TextEdit::singleline(&mut self.export_dir_input).desired_width(130.0));
                if ui.button("Browse Folder...").clicked() {
                    if let Some(folder) = rfd::FileDialog::new().pick_folder() {
                        self.export_dir_input = folder.display().to_string();
                    }
                }
                ui.label("Slot:");
                ui.add(egui::TextEdit::singleline(&mut self.slot_name_input).desired_width(120.0));
            });
            cols[1].horizontal_wrapped(|ui| {
                if ui.button("Export Raven .selections.txt").clicked() {
                    self.export_raven_and_csv(true, false);
                }
                if ui.button("Export NABat/Avian .csv").clicked() {
                    self.export_raven_and_csv(false, true);
                }
                if ui.button("Export .zc Dots").clicked() {
                    self.export_zc_file();
                }
                if ui.button("Export SHA-256 Workset").clicked() {
                    self.export_workset_envelope();
                }
                if ui
                    .button("Classifier SNR / Confusion (JSON+CSV)")
                    .on_hover_text("Evaluate all 9 species presets across SNR thresholds and export confusion matrix JSON + CSV")
                    .clicked()
                {
                    self.export_classifier_diagnostic();
                }
                if ui.button("Import .sonoworkset.json...").clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("SonoWing Workset", &["json"])
                        .pick_file()
                    {
                        self.import_workset_from_path(&path);
                    }
                }
                if ui.button("Save SQLite (F5)").clicked() {
                    self.quick_save_sqlite();
                }
            });
        });
    }

    fn resolved_export_dir(&self) -> PathBuf {
        let trimmed = self.export_dir_input.trim();
        if trimmed.is_empty() {
            PathBuf::from(".")
        } else {
            PathBuf::from(trimmed)
        }
    }

    fn export_audible_wav(&mut self, mode: AuditionMode) {
        let dir = self.resolved_export_dir();
        if let Err(e) = std::fs::create_dir_all(&dir) {
            self.status_banner = format!("Cannot create export directory: {e}");
            return;
        }
        let audible = render_audible_recording(&self.raw_recording, mode, 48_000);
        let out_path = dir.join(&audible.source_name);
        match write_wav_with_guano(
            &out_path,
            &audible.samples,
            audible.sample_rate_hz,
            audible.guano.as_ref(),
        ) {
            Ok(()) => {
                self.status_banner = format!(
                    "Wrote playable 48 kHz WAV ({}) to '{}'",
                    mode.label(),
                    out_path.display()
                );
            }
            Err(e) => self.status_banner = format!("WAV export error: {e}"),
        }
    }

    fn export_raven_and_csv(&mut self, do_raven: bool, do_csv: bool) {
        let dir = self.resolved_export_dir();
        if let Err(e) = std::fs::create_dir_all(&dir) {
            self.status_banner = format!("Cannot create export directory: {e}");
            return;
        }
        let stem = self
            .raw_recording
            .source_name
            .rsplit_once('.')
            .map(|(s, _)| s)
            .unwrap_or(&self.raw_recording.source_name);

        if do_raven {
            let p = dir.join(format!("{stem}.Table.1.selections.txt"));
            match write_raven_selection_table(
                &p,
                &self.raw_recording.source_name,
                &self.detected_calls,
                &self.harmonic_profiles,
                &self.cluster_report,
            ) {
                Ok(()) => {
                    self.status_banner =
                        format!("Exported Raven Pro 1.6 selection table '{}'", p.display())
                }
                Err(e) => self.status_banner = format!("Raven export failed: {e}"),
            }
        }
        if do_csv {
            let p = dir.join(format!("{stem}_sonowing_v1_1_summary.csv"));
            match write_calls_csv(
                &p,
                &self.raw_recording.source_name,
                self.raw_recording.sample_rate_hz,
                &self.detected_calls,
                &self.harmonic_profiles,
                &self.cluster_report,
                &self.soundscape_indices,
            ) {
                Ok(()) => self.status_banner = format!("Exported RFC 4180 CSV '{}'", p.display()),
                Err(e) => self.status_banner = format!("CSV export failed: {e}"),
            }
        }
    }

    fn export_zc_file(&mut self) {
        let dir = self.resolved_export_dir();
        if let Err(e) = std::fs::create_dir_all(&dir) {
            self.status_banner = format!("Cannot create export directory: {e}");
            return;
        }
        let stem = self
            .raw_recording
            .source_name
            .rsplit_once('.')
            .map(|(s, _)| s)
            .unwrap_or(&self.raw_recording.source_name);
        let p = dir.join(format!("{stem}.zc"));
        let seq = ZeroCrossSequence {
            source_name: self.raw_recording.source_name.clone(),
            division_ratio: self.zc_division_ratio,
            guano: self.raw_recording.guano.clone(),
            dots: self.zc_dots.clone(),
        };
        match write_zc_dot_table(&p, &seq) {
            Ok(()) => {
                self.status_banner = format!("Exported zero-crossing sequence '{}'", p.display())
            }
            Err(e) => self.status_banner = format!("ZC export failed: {e}"),
        }
    }

    fn build_current_workset_payload(&self) -> WorksetPayload {
        WorksetPayload {
            schema_version: "1.1.0".to_string(),
            source_name: self.raw_recording.source_name.clone(),
            source_path: self
                .current_source_path
                .as_ref()
                .map(|p| p.display().to_string()),
            preset_code: self.current_preset.map(|p| p.code().to_string()),
            sample_rate_hz: self.raw_recording.sample_rate_hz,
            duration_s: self.raw_recording.duration_s(),
            guano: self.raw_recording.guano.clone(),
            detected_calls: self.detected_calls.clone(),
            harmonic_profiles: self.harmonic_profiles.clone(),
            cluster_report: self.cluster_report.clone(),
            soundscape_indices: self.soundscape_indices.clone(),
        }
    }

    fn export_workset_envelope(&mut self) {
        let dir = self.resolved_export_dir();
        if let Err(e) = std::fs::create_dir_all(&dir) {
            self.status_banner = format!("Cannot create export directory: {e}");
            return;
        }
        let stem = self
            .raw_recording
            .source_name
            .rsplit_once('.')
            .map(|(s, _)| s)
            .unwrap_or(&self.raw_recording.source_name);
        let p = dir.join(format!("{stem}.sonoworkset.json"));
        let payload = self.build_current_workset_payload();
        match SignedWorksetEnvelope::build(payload).and_then(|env| env.save_to_file(&p)) {
            Ok(()) => {
                self.status_banner =
                    format!("Saved SHA-256 verified v1.1.0 workset '{}'", p.display());
            }
            Err(e) => self.status_banner = format!("Workset export error: {e}"),
        }
    }

    fn render_central_waveform_and_spectrogram(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default().show(ctx, |ui| {
            let dur_s = self.raw_recording.duration_s().max(0.05);
            let nyq_khz = (self.raw_recording.nyquist_hz() * 0.001).max(1.0);
            let t_span = (self.view_end_s - self.view_start_s).max(1e-5);

            // Slim Canvas Transport & Zoom Toolbar
            ui.horizontal_wrapped(|bar| {
                if bar.button("Play 10x").clicked() {
                    self.start_audio_playback(AuditionMode::TimeExpansion10x);
                }
                if bar.button("Play 20x").clicked() {
                    self.start_audio_playback(AuditionMode::TimeExpansion20x);
                }
                if bar.button("Play Het").clicked() {
                    self.start_audio_playback(AuditionMode::Heterodyne {
                        carrier_khz: self.heterodyne_carrier_khz,
                    });
                }
                if self.audio_player.is_playing() {
                    let pause_lbl = if self.audio_player.is_paused() {
                        "Resume"
                    } else {
                        "Pause"
                    };
                    if bar.button(pause_lbl).clicked() {
                        self.audio_player.pause_or_resume();
                    }
                    if bar.button("Stop").clicked() {
                        self.audio_player.stop();
                        self.status_banner = "Stopped audio playback.".to_string();
                    }
                }
                bar.separator();
                if bar
                    .button("Reset Zoom (Z)")
                    .on_hover_text("Reset full recording time & Nyquist frequency zoom (Hotkeys: 0 or Z)")
                    .clicked()
                {
                    self.view_start_s = 0.0;
                    self.view_end_s = dur_s;
                    self.freq_min_khz = 0.0;
                    self.freq_max_khz = nyq_khz;
                    self.spec_dirty = true;
                }
                if bar
                    .checkbox(&mut self.log_freq_axis, "Log kHz")
                    .on_hover_text("Toggle logarithmic kHz Y-axis scaling")
                    .changed()
                {
                    self.spec_dirty = true;
                }
                if let Some((dt_ms, f_lo, f_hi, slope, _, peak_db)) = self.caliper_summary() {
                    bar.separator();
                    bar.small(format!(
                        "Caliper: {dt_ms:.1} ms | {f_lo:.1}-{f_hi:.1} kHz | {slope:+.2} kHz/ms | {peak_db:.1} dBFS"
                    ));
                    if bar
                        .button("Apply Bandpass to Selection")
                        .on_hover_text("Filter recording with 4th-order zero-phase Butterworth bandpass matching caliper bounds")
                        .clicked()
                    {
                        self.bandpass_low_khz = f_lo.clamp(0.2, nyq_khz * 0.9);
                        self.bandpass_high_khz = f_hi.clamp(self.bandpass_low_khz + 0.5, nyq_khz * 0.98);
                        self.apply_bandpass = true;
                        self.recompute_full_pipeline(false);
                        self.status_banner = format!(
                            "Applied zero-phase bandpass {:.1}-{:.1} kHz from caliper selection.",
                            self.bandpass_low_khz, self.bandpass_high_khz
                        );
                    }
                    if bar.small_button("Clear").clicked() {
                        self.caliper_start = None;
                        self.caliper_end = None;
                        self.caliper_dragging = false;
                    }
                }
                let win_lbl = if t_span <= 2.0 {
                    format!(
                        "Window: {:.1}-{:.1} ms | {:.1}-{:.1} kHz",
                        self.view_start_s * 1000.0,
                        self.view_end_s * 1000.0,
                        self.freq_min_khz,
                        self.freq_max_khz
                    )
                } else {
                    format!(
                        "Window: {:.2}-{:.2} s | {:.1}-{:.1} kHz",
                        self.view_start_s,
                        self.view_end_s,
                        self.freq_min_khz,
                        self.freq_max_khz
                    )
                };
                bar.small(win_lbl);
            });
            ui.add_space(4.0);

            let avail = ui.available_size();
            let y_axis_w = 58.0_f32;
            let right_pad = 58.0_f32;
            let x_axis_h = 24.0_f32;

            let wave_h = (avail.y * 0.26).clamp(88.0, 196.0);
            let spec_outer_h = (avail.y - wave_h - 10.0).max(150.0);

            let (wave_outer, wave_resp) =
                ui.allocate_exact_size(Vec2::new(avail.x, wave_h), Sense::click_and_drag());
            let wave_plot_rect = Rect::from_min_max(
                Pos2::new((wave_outer.left() + y_axis_w).min(wave_outer.right() - 40.0), wave_outer.top()),
                Pos2::new((wave_outer.right() - right_pad).max(wave_outer.left() + y_axis_w + 20.0), wave_outer.bottom()),
            );
            self.paint_oscillogram(
                ui.painter_at(wave_outer),
                ui.painter_at(wave_plot_rect),
                wave_outer,
                wave_plot_rect,
            );

            ui.add_space(6.0);

            let (spec_outer, spec_resp) =
                ui.allocate_exact_size(Vec2::new(avail.x, spec_outer_h), Sense::click_and_drag());
            let spec_plot_rect = Rect::from_min_max(
                Pos2::new((spec_outer.left() + y_axis_w).min(spec_outer.right() - 40.0), spec_outer.top()),
                Pos2::new(
                    (spec_outer.right() - right_pad).max(spec_outer.left() + y_axis_w + 20.0),
                    (spec_outer.bottom() - x_axis_h).max(spec_outer.top() + 40.0),
                ),
            );
            self.paint_spectrogram_canvas(
                ui.painter_at(spec_outer),
                ui.painter_at(spec_plot_rect),
                spec_outer,
                spec_plot_rect,
                &spec_resp,
            );

            // Double-click either canvas resets full zoom
            if wave_resp.double_clicked() || spec_resp.double_clicked() {
                self.view_start_s = 0.0;
                self.view_end_s = dur_s;
                self.freq_min_khz = 0.0;
                self.freq_max_khz = nyq_khz;
                self.spec_dirty = true;
            }

            // Scroll-wheel zoom anchored under cursor
            let pointer_pos = ctx.input(|i| i.pointer.hover_pos());
            if let Some(ppos) = pointer_pos {
                if wave_outer.contains(ppos) || spec_outer.contains(ppos) {
                    let (scroll_y, zoom_delta, shift_down, ctrl_down) = ctx.input(|i| {
                        (
                            i.smooth_scroll_delta.y,
                            i.zoom_delta(),
                            i.modifiers.shift,
                            i.modifiers.ctrl || i.modifiers.command,
                        )
                    });
                    let zoom_factor = if (zoom_delta - 1.0).abs() > 1e-3 {
                        (1.0 / zoom_delta as f64).clamp(0.5, 2.0)
                    } else if scroll_y.abs() > 0.25 {
                        0.85_f64.powf((scroll_y as f64) / 40.0)
                    } else {
                        1.0
                    };
                    if (zoom_factor - 1.0).abs() > 1e-4 {
                        let in_y_gutter = spec_outer.contains(ppos) && ppos.x < spec_plot_rect.left();
                        let in_x_gutter = spec_outer.contains(ppos) && ppos.y > spec_plot_rect.bottom();
                        let in_wave = wave_outer.contains(ppos);
                        let zoom_time = !in_y_gutter && (!shift_down || ctrl_down || in_wave || in_x_gutter);
                        let zoom_freq = !in_wave && !in_x_gutter && (!ctrl_down || shift_down || in_y_gutter);

                        if zoom_time {
                            let u = ((ppos.x - spec_plot_rect.left()) / spec_plot_rect.width().max(1.0))
                                .clamp(0.0, 1.0) as f64;
                            let (ns, ne) = zoom_range_anchored(
                                self.view_start_s,
                                self.view_end_s,
                                0.0,
                                dur_s,
                                u,
                                zoom_factor,
                                0.005_f64.min(dur_s),
                            );
                            self.view_start_s = ns;
                            self.view_end_s = ne;
                            self.spec_dirty = true;
                        }
                        if zoom_freq {
                            let v = 1.0
                                - ((ppos.y - spec_plot_rect.top()) / spec_plot_rect.height().max(1.0))
                                    .clamp(0.0, 1.0) as f64;
                            let (nf0, nf1) = zoom_range_anchored(
                                self.freq_min_khz,
                                self.freq_max_khz,
                                0.0,
                                nyq_khz,
                                v,
                                zoom_factor,
                                1.0_f64.min(nyq_khz),
                            );
                            self.freq_min_khz = nf0;
                            self.freq_max_khz = nf1;
                            self.spec_dirty = true;
                        }
                    }
                }
            }

            // Right-drag or middle-drag pan on spectrogram
            let pan_delta = ctx.input(|i| {
                if i.pointer.secondary_down() || i.pointer.middle_down() {
                    i.pointer.delta()
                } else {
                    Vec2::ZERO
                }
            });
            if (spec_resp.dragged_by(egui::PointerButton::Secondary)
                || spec_resp.dragged_by(egui::PointerButton::Middle))
                && pan_delta != Vec2::ZERO
            {
                let cur_t_span = (self.view_end_s - self.view_start_s).max(1e-4);
                let cur_f_span = (self.freq_max_khz - self.freq_min_khz).max(0.2);
                let dt = -(pan_delta.x as f64 / spec_plot_rect.width().max(1.0) as f64) * cur_t_span;
                let df = (pan_delta.y as f64 / spec_plot_rect.height().max(1.0) as f64) * cur_f_span;

                let mut ns = self.view_start_s + dt;
                let mut ne = self.view_end_s + dt;
                if ns < 0.0 {
                    ne -= ns;
                    ns = 0.0;
                }
                if ne > dur_s {
                    ns -= ne - dur_s;
                    ne = dur_s;
                }
                self.view_start_s = ns.max(0.0);
                self.view_end_s = ne.min(dur_s).max(self.view_start_s + 1e-4);

                let mut nf0 = self.freq_min_khz + df;
                let mut nf1 = self.freq_max_khz + df;
                if nf0 < 0.0 {
                    nf1 -= nf0;
                    nf0 = 0.0;
                }
                if nf1 > nyq_khz {
                    nf0 -= nf1 - nyq_khz;
                    nf1 = nyq_khz;
                }
                self.freq_min_khz = nf0.max(0.0);
                self.freq_max_khz = nf1.min(nyq_khz).max(self.freq_min_khz + 0.5);
                self.spec_dirty = true;
            }

            // Shift+Drag spectrogram caliper vs. left-click/drag playhead & call selection
            let shift_down_now = ctx.input(|i| i.modifiers.shift);
            if shift_down_now && spec_resp.drag_started_by(egui::PointerButton::Primary) {
                if let Some(pos) = spec_resp.interact_pointer_pos() {
                    let u = ((pos.x - spec_plot_rect.left()) / spec_plot_rect.width().max(1.0))
                        .clamp(0.0, 1.0) as f64;
                    let v = 1.0
                        - ((pos.y - spec_plot_rect.top()) / spec_plot_rect.height().max(1.0))
                            .clamp(0.0, 1.0) as f64;
                    let pt = (
                        self.view_start_s + u * (self.view_end_s - self.view_start_s),
                        self.norm_y_to_freq(v),
                    );
                    self.caliper_start = Some(pt);
                    self.caliper_end = Some(pt);
                    self.caliper_dragging = true;
                }
            } else if self.caliper_dragging && spec_resp.dragged_by(egui::PointerButton::Primary) {
                if let Some(pos) = spec_resp.interact_pointer_pos() {
                    let u = ((pos.x - spec_plot_rect.left()) / spec_plot_rect.width().max(1.0))
                        .clamp(0.0, 1.0) as f64;
                    let v = 1.0
                        - ((pos.y - spec_plot_rect.top()) / spec_plot_rect.height().max(1.0))
                            .clamp(0.0, 1.0) as f64;
                    self.caliper_end = Some((
                        self.view_start_s + u * (self.view_end_s - self.view_start_s),
                        self.norm_y_to_freq(v),
                    ));
                }
            } else {
                if self.caliper_dragging && spec_resp.drag_stopped_by(egui::PointerButton::Primary) {
                    self.caliper_dragging = false;
                }
                if !shift_down_now {
                    for (plot_rect, resp) in [(wave_plot_rect, &wave_resp), (spec_plot_rect, &spec_resp)] {
                        if resp.clicked_by(egui::PointerButton::Primary)
                            || resp.dragged_by(egui::PointerButton::Primary)
                        {
                            if let Some(pos) = resp.interact_pointer_pos() {
                                let u = ((pos.x - plot_rect.left()) / plot_rect.width().max(1.0))
                                    .clamp(0.0, 1.0);
                                let t_click =
                                    self.view_start_s + (u as f64) * (self.view_end_s - self.view_start_s);
                                self.cursor_frame = self.time_to_frame(t_click);
                                if let Some((idx, _)) = self
                                    .detected_calls
                                    .iter()
                                    .enumerate()
                                    .find(|(_, ev)| t_click >= ev.begin_time_s && t_click <= ev.end_time_s)
                                {
                                    self.selected_call_idx = Some(idx);
                                }
                            }
                        }
                    }
                }
            }
        });
    }

    fn paint_oscillogram(
        &self,
        outer_painter: egui::Painter,
        painter: egui::Painter,
        outer_rect: Rect,
        rect: Rect,
    ) {
        // Y-gutter labels for oscillogram
        let gutter_col = Color32::from_rgb(154, 174, 200);
        outer_painter.text(
            Pos2::new(rect.left() - 6.0, rect.top() + 4.0),
            egui::Align2::RIGHT_TOP,
            "+1.0",
            FontId::monospace(9.5),
            gutter_col,
        );
        outer_painter.text(
            Pos2::new(rect.left() - 6.0, rect.center().y),
            egui::Align2::RIGHT_CENTER,
            "Amp",
            FontId::monospace(9.5),
            Color32::from_rgb(130, 198, 194),
        );
        outer_painter.text(
            Pos2::new(rect.left() - 6.0, rect.bottom() - 4.0),
            egui::Align2::RIGHT_BOTTOM,
            "-1.0",
            FontId::monospace(9.5),
            gutter_col,
        );
        let _ = outer_rect;

        painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(12, 16, 23));
        painter.rect_stroke(
            rect,
            CornerRadius::same(4),
            Stroke::new(1.0_f32, Color32::from_rgb(44, 56, 74)),
            StrokeKind::Inside,
        );

        let mid_y = rect.center().y;
        painter.line_segment(
            [Pos2::new(rect.left(), mid_y), Pos2::new(rect.right(), mid_y)],
            Stroke::new(1.0_f32, Color32::from_rgb(35, 45, 60)),
        );

        let sr = self.raw_recording.sample_rate_hz as f64;
        let s0 = ((self.view_start_s * sr) as usize).min(self.filtered_samples.len());
        let s1 = ((self.view_end_s * sr) as usize)
            .min(self.filtered_samples.len())
            .max(s0);
        let cols = (rect.width() as usize).clamp(64, 2048);
        let buckets = downsample_waveform_minmax(&self.filtered_samples, s0, s1, cols);

        let half_h = rect.height() * 0.46;
        for (c, &(lo, hi)) in buckets.iter().enumerate() {
            let x = rect.left() + (c as f32 / cols as f32) * rect.width();
            let y0 = mid_y - hi * half_h;
            let y1 = mid_y - lo * half_h;
            painter.line_segment(
                [Pos2::new(x, y0), Pos2::new(x, y1)],
                Stroke::new(1.0_f32, Color32::from_rgb(90, 210, 198)),
            );
        }

        if self.show_tkeo_overlay && !self.tkeo_trace.is_empty() {
            let tkeo_buckets = downsample_waveform_minmax(&self.tkeo_trace, s0, s1, cols / 2);
            let max_tkeo = tkeo_buckets
                .iter()
                .fold(1e-6_f32, |a, &(_, hi)| a.max(hi));
            let mut prev: Option<Pos2> = None;
            let n_tk = tkeo_buckets.len().max(1);
            for (i, &(_, hi)) in tkeo_buckets.iter().enumerate() {
                let x = rect.left() + (i as f32 / n_tk as f32) * rect.width();
                let norm = (hi / max_tkeo).sqrt().clamp(0.0, 1.0);
                let y = rect.bottom() - 4.0 - norm * (rect.height() * 0.42);
                let pt = Pos2::new(x, y);
                if let Some(p0) = prev {
                    painter.line_segment(
                        [p0, pt],
                        Stroke::new(1.2_f32, Color32::from_rgb(248, 165, 75)),
                    );
                }
                prev = Some(pt);
            }
        }

        let t_span = (self.view_end_s - self.view_start_s).max(1e-5);
        if self.show_call_boxes {
            for (idx, ev) in self.detected_calls.iter().enumerate() {
                if ev.end_time_s < self.view_start_s || ev.begin_time_s > self.view_end_s {
                    continue;
                }
                let x0 = rect.left()
                    + (((ev.begin_time_s - self.view_start_s) / t_span) as f32 * rect.width())
                        .clamp(0.0, rect.width());
                let x1 = rect.left()
                    + (((ev.end_time_s - self.view_start_s) / t_span) as f32 * rect.width())
                        .clamp(0.0, rect.width());
                let fill = if Some(idx) == self.selected_call_idx {
                    Color32::from_rgba_unmultiplied(255, 215, 90, 38)
                } else {
                    Color32::from_rgba_unmultiplied(90, 185, 255, 20)
                };
                painter.rect_filled(
                    Rect::from_min_max(
                        Pos2::new(x0, rect.top()),
                        Pos2::new(x1.max(x0 + 2.0), rect.bottom()),
                    ),
                    CornerRadius::ZERO,
                    fill,
                );
            }
        }

        let cur_t = self.spectrogram.frame_time_s(self.cursor_frame);
        if cur_t >= self.view_start_s && cur_t <= self.view_end_s {
            let cx = rect.left() + ((cur_t - self.view_start_s) / t_span) as f32 * rect.width();
            painter.line_segment(
                [Pos2::new(cx, rect.top()), Pos2::new(cx, rect.bottom())],
                Stroke::new(1.3_f32, Color32::from_rgb(255, 232, 120)),
            );
        }
    }

    fn paint_spectrogram_canvas(
        &self,
        outer_painter: egui::Painter,
        painter: egui::Painter,
        outer_rect: Rect,
        rect: Rect,
        resp: &egui::Response,
    ) {
        if let Some(ref tex) = self.spec_texture {
            painter.image(
                tex.id(),
                rect,
                Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
        } else {
            painter.rect_filled(rect, CornerRadius::same(4), Color32::BLACK);
        }

        let t_span = (self.view_end_s - self.view_start_s).max(1e-5);
        let f_span = (self.freq_max_khz - self.freq_min_khz).max(0.2);

        // Clean kHz Y-axis ticks & labels in left gutter (Linear or Log-kHz)
        let axis_col = Color32::from_rgb(176, 194, 218);
        let grid_stroke = Stroke::new(0.7_f32, Color32::from_rgba_unmultiplied(200, 215, 235, 34));
        let tick_stroke = Stroke::new(1.0_f32, Color32::from_rgb(122, 142, 168));

        outer_painter.text(
            Pos2::new(rect.left() - 6.0, rect.top() + 2.0),
            egui::Align2::RIGHT_TOP,
            if self.log_freq_axis { "kHz(lg)" } else { "kHz" },
            FontId::monospace(10.0),
            Color32::from_rgb(132, 214, 200),
        );
        let y_ticks: Vec<f64> = if self.log_freq_axis {
            let (f_lo, f_hi) = self.log_freq_bounds();
            [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 20.0, 30.0, 50.0, 80.0, 120.0, 180.0]
                .into_iter()
                .filter(|&f| f >= f_lo && f <= f_hi)
                .collect()
        } else {
            nice_axis_ticks(self.freq_min_khz, self.freq_max_khz, 7)
        };
        let mut last_y_lbl = f32::INFINITY;
        for fk in y_ticks {
            let frac = self.freq_to_norm_y(fk);
            if !(-0.001..=1.001).contains(&frac) {
                continue;
            }
            let y = rect.bottom() - frac * rect.height();
            painter.line_segment([Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)], grid_stroke);
            outer_painter.line_segment(
                [Pos2::new(rect.left() - 4.0, y), Pos2::new(rect.left(), y)],
                tick_stroke,
            );
            if (last_y_lbl - y).abs() >= 18.0 && y >= rect.top() + 14.0 {
                let lbl = if fk < 2.0 || (!self.log_freq_axis && f_span < 5.0) {
                    format!("{fk:.1}")
                } else {
                    format!("{fk:.0}")
                };
                outer_painter.text(
                    Pos2::new(rect.left() - 6.0, y),
                    egui::Align2::RIGHT_CENTER,
                    lbl,
                    FontId::monospace(10.0),
                    axis_col,
                );
                last_y_lbl = y;
            }
        }

        // Vertical dBFS Colorbar Legend in right gutter
        let cb_x0 = rect.right() + 8.0;
        let cb_w = 12.0_f32;
        if outer_rect.right() >= cb_x0 + cb_w + 20.0 {
            let strips = 48usize;
            let strip_h = rect.height() / strips as f32;
            for i in 0..strips {
                let unit = 1.0 - (i as f32 + 0.5) / strips as f32;
                let y0 = rect.top() + i as f32 * strip_h;
                let sr = Rect::from_min_max(
                    Pos2::new(cb_x0, y0),
                    Pos2::new(cb_x0 + cb_w, (y0 + strip_h + 0.5).min(rect.bottom())),
                );
                outer_painter.rect_filled(sr, CornerRadius::ZERO, self.palette.map_unit(unit));
            }
            outer_painter.rect_stroke(
                Rect::from_min_max(Pos2::new(cb_x0, rect.top()), Pos2::new(cb_x0 + cb_w, rect.bottom())),
                CornerRadius::ZERO,
                tick_stroke,
                StrokeKind::Outside,
            );
            let ceil_db = -6.0 + self.gain_offset_db;
            let floor_db = ceil_db - self.dynamic_range_db.max(18.0);
            let mid_db = 0.5 * (ceil_db + floor_db);
            outer_painter.text(
                Pos2::new(cb_x0 + cb_w + 4.0, rect.top()),
                egui::Align2::LEFT_TOP,
                format!("{ceil_db:.0}"),
                FontId::monospace(9.0),
                axis_col,
            );
            outer_painter.text(
                Pos2::new(cb_x0 + cb_w + 4.0, rect.center().y),
                egui::Align2::LEFT_CENTER,
                format!("{mid_db:.0}"),
                FontId::monospace(9.0),
                axis_col,
            );
            outer_painter.text(
                Pos2::new(cb_x0 + cb_w + 4.0, rect.bottom()),
                egui::Align2::LEFT_BOTTOM,
                format!("{floor_db:.0}dB"),
                FontId::monospace(9.0),
                axis_col,
            );
        }

        // Clean ms / s X-axis ticks & labels in bottom gutter
        let use_ms = t_span <= 2.0;
        let x_ticks = nice_axis_ticks(self.view_start_s, self.view_end_s, 8);
        let mut last_x_lbl = -1.0e6_f32;
        for ts in x_ticks {
            let frac = ((ts - self.view_start_s) / t_span) as f32;
            if !(-0.001..=1.001).contains(&frac) {
                continue;
            }
            let x = rect.left() + frac * rect.width();
            painter.line_segment([Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())], grid_stroke);
            outer_painter.line_segment(
                [Pos2::new(x, rect.bottom()), Pos2::new(x, rect.bottom() + 4.0)],
                tick_stroke,
            );
            if x - last_x_lbl >= 64.0 && x <= rect.right() - 18.0 {
                let lbl = if use_ms {
                    let ms = ts * 1000.0;
                    if t_span * 1000.0 < 25.0 {
                        format!("{ms:.1} ms")
                    } else {
                        format!("{ms:.0} ms")
                    }
                } else if t_span < 10.0 {
                    format!("{ts:.2} s")
                } else {
                    format!("{ts:.1} s")
                };
                let align = if x < rect.left() + 26.0 {
                    egui::Align2::LEFT_TOP
                } else {
                    egui::Align2::CENTER_TOP
                };
                outer_painter.text(
                    Pos2::new(x, rect.bottom() + 6.0),
                    align,
                    lbl,
                    FontId::monospace(10.0),
                    axis_col,
                );
                last_x_lbl = x;
            }
        }
        let _ = outer_rect;

        if self.show_zc_overlay {
            for d in &self.zc_dots {
                if d.time_s < self.view_start_s || d.time_s > self.view_end_s {
                    continue;
                }
                let fk = d.freq_hz * 0.001;
                if fk < self.freq_min_khz || fk > self.freq_max_khz {
                    continue;
                }
                let x = rect.left() + ((d.time_s - self.view_start_s) / t_span) as f32 * rect.width();
                let y = rect.bottom() - self.freq_to_norm_y(fk).clamp(0.0, 1.0) * rect.height();
                painter.circle_filled(Pos2::new(x, y), 2.0, Color32::from_rgb(95, 250, 165));
            }
        }

        if self.show_call_boxes {
            for (idx, ev) in self.detected_calls.iter().enumerate() {
                if ev.end_time_s < self.view_start_s || ev.begin_time_s > self.view_end_s {
                    continue;
                }
                if ev.f_max_khz >= self.freq_min_khz && ev.f_min_khz <= self.freq_max_khz {
                    let x0 = rect.left()
                        + (((ev.begin_time_s - self.view_start_s) / t_span) as f32 * rect.width())
                            .clamp(0.0, rect.width());
                    let x1 = rect.left()
                        + (((ev.end_time_s - self.view_start_s) / t_span) as f32 * rect.width())
                            .clamp(0.0, rect.width());
                    let y_hi = rect.bottom()
                        - (self.freq_to_norm_y(ev.f_max_khz) * rect.height())
                            .clamp(0.0, rect.height());
                    let y_lo = rect.bottom()
                        - (self.freq_to_norm_y(ev.f_min_khz) * rect.height())
                            .clamp(0.0, rect.height());

                    let box_color = match ev.phase {
                        BehavioralPhase::TerminalFeedingBuzz => Color32::from_rgb(255, 102, 138),
                        BehavioralPhase::ApproachPhase => Color32::from_rgb(255, 190, 88),
                        BehavioralPhase::SearchPhase => Color32::from_rgb(88, 224, 255),
                        BehavioralPhase::NocturnalFlightCall => Color32::from_rgb(118, 245, 158),
                        BehavioralPhase::TerritorialOrContactVocalization => {
                            Color32::from_rgb(172, 232, 118)
                        }
                    };
                    let stroke_w = if Some(idx) == self.selected_call_idx {
                        2.2_f32
                    } else {
                        1.2_f32
                    };
                    let call_rect = Rect::from_min_max(
                        Pos2::new(x0, y_hi.min(y_lo - 4.0)),
                        Pos2::new(x1.max(x0 + 4.0), y_lo),
                    );
                    painter.rect_stroke(
                        call_rect,
                        CornerRadius::same(2),
                        Stroke::new(stroke_w, box_color),
                        StrokeKind::Inside,
                    );

                    let cl_badge = self
                        .cluster_report
                        .points
                        .get(idx)
                        .map(|p| format!("C{}", p.cluster_id + 1))
                        .unwrap_or_default();
                    let tag_x = call_rect.left().min(rect.right() - 74.0).max(rect.left() + 2.0);
                    let tag_y = (call_rect.top() - 13.0).max(rect.top() + 2.0);
                    painter.text(
                        Pos2::new(tag_x, tag_y),
                        egui::Align2::LEFT_TOP,
                        format!("#{} {} {}", ev.id, ev.primary_code(), cl_badge),
                        FontId::monospace(10.5),
                        box_color,
                    );

                    if self.show_ridge_overlay && ev.ridge_trace.len() >= 2 {
                        for pair in ev.ridge_trace.windows(2) {
                            let (t0, f0) = pair[0];
                            let (t1, f1) = pair[1];
                            let px0 = rect.left()
                                + ((t0 - self.view_start_s) / t_span) as f32 * rect.width();
                            let py0 = rect.bottom()
                                - self.freq_to_norm_y(f0).clamp(0.0, 1.0) * rect.height();
                            let px1 = rect.left()
                                + ((t1 - self.view_start_s) / t_span) as f32 * rect.width();
                            let py1 = rect.bottom()
                                - self.freq_to_norm_y(f1).clamp(0.0, 1.0) * rect.height();
                            painter.line_segment(
                                [Pos2::new(px0, py0), Pos2::new(px1, py1)],
                                Stroke::new(1.8_f32, Color32::from_rgb(120, 255, 235)),
                            );
                        }
                    }
                }

                // Multi-Harmonic Stack Overtone Contours (2f0..5f0)
                if self.show_harmonics_overlay {
                    if let Some(hp) = self.harmonic_profiles.get(idx) {
                        for (order, pts) in &hp.overtone_contours {
                            let h_col = match order {
                                2 => Color32::from_rgb(255, 214, 102),
                                3 => Color32::from_rgb(218, 152, 255),
                                _ => Color32::from_rgb(255, 148, 194),
                            };
                            for pair in pts.windows(2) {
                                let (t0, f0) = pair[0];
                                let (t1, f1) = pair[1];
                                if (f0 > self.freq_max_khz && f1 > self.freq_max_khz)
                                    || (f0 < self.freq_min_khz && f1 < self.freq_min_khz)
                                {
                                    continue;
                                }
                                let px0 = rect.left()
                                    + ((t0 - self.view_start_s) / t_span) as f32 * rect.width();
                                let py0 = rect.bottom()
                                    - self.freq_to_norm_y(f0).clamp(0.0, 1.0) * rect.height();
                                let px1 = rect.left()
                                    + ((t1 - self.view_start_s) / t_span) as f32 * rect.width();
                                let py1 = rect.bottom()
                                    - self.freq_to_norm_y(f1).clamp(0.0, 1.0) * rect.height();
                                painter.line_segment(
                                    [Pos2::new(px0, py0), Pos2::new(px1, py1)],
                                    Stroke::new(1.3_f32, h_col),
                                );
                            }
                        }
                    }
                }
            }
        }

        let cur_t = self.spectrogram.frame_time_s(self.cursor_frame);
        if cur_t >= self.view_start_s && cur_t <= self.view_end_s {
            let cx = rect.left() + ((cur_t - self.view_start_s) / t_span) as f32 * rect.width();
            painter.line_segment(
                [Pos2::new(cx, rect.top()), Pos2::new(cx, rect.bottom())],
                Stroke::new(1.2_f32, Color32::from_rgb(255, 232, 120)),
            );
        }

        if let (Some((t0, f0)), Some((t1, f1))) = (self.caliper_start, self.caliper_end) {
            let x0 = rect.left() + (((t0 - self.view_start_s) / t_span) as f32 * rect.width()).clamp(0.0, rect.width());
            let y0 = rect.bottom() - self.freq_to_norm_y(f0).clamp(0.0, 1.0) * rect.height();
            let x1 = rect.left() + (((t1 - self.view_start_s) / t_span) as f32 * rect.width()).clamp(0.0, rect.width());
            let y1 = rect.bottom() - self.freq_to_norm_y(f1).clamp(0.0, 1.0) * rect.height();
            let cal_rect = Rect::from_min_max(
                Pos2::new(x0.min(x1), y0.min(y1)),
                Pos2::new(x0.max(x1), y0.max(y1)),
            );
            painter.rect_filled(
                cal_rect,
                CornerRadius::ZERO,
                Color32::from_rgba_unmultiplied(80, 220, 255, 28),
            );
            painter.rect_stroke(
                cal_rect,
                CornerRadius::ZERO,
                Stroke::new(1.5_f32, Color32::from_rgb(95, 235, 255)),
                StrokeKind::Inside,
            );
            painter.line_segment(
                [Pos2::new(x0, y0), Pos2::new(x1, y1)],
                Stroke::new(1.5_f32, Color32::from_rgb(255, 210, 90)),
            );
            if let Some((dt_ms, f_lo, f_hi, slope, _, peak_db)) = self.caliper_summary() {
                let cal_lbl = format!(
                    "dt={dt_ms:.1}ms | {f_lo:.1}-{f_hi:.1}kHz | {slope:+.2}kHz/ms | pk={peak_db:.1}dBFS"
                );
                let tx = (cal_rect.left() + 4.0).min((rect.right() - 280.0).max(rect.left() + 4.0));
                let ty = (cal_rect.top() - 16.0).max(rect.top() + 4.0);
                painter.text(
                    Pos2::new(tx, ty),
                    egui::Align2::LEFT_TOP,
                    cal_lbl,
                    FontId::monospace(10.0),
                    Color32::from_rgb(130, 245, 255),
                );
            }
        }

        if let Some(hpos) = resp.hover_pos() {
            if rect.contains(hpos) {
                let u = ((hpos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
                let v = 1.0 - ((hpos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0);
                let ht_s = self.view_start_s + (u as f64) * t_span;
                let hf_khz = self.norm_y_to_freq(v as f64);
                let fr = self.time_to_frame(ht_s);
                let bin = self.spectrogram.freq_to_bin(hf_khz * 1000.0);
                let db = self.spectrogram.db_at(fr, bin);

                let text = format!("Hover: {ht_s:.4} s | {hf_khz:.2} kHz | {db:.1} dBFS");
                let pill_w = (text.len() as f32) * 6.8 + 14.0;
                let pill_rect = Rect::from_min_max(
                    Pos2::new((rect.right() - 8.0 - pill_w).max(rect.left() + 4.0), rect.top() + 4.0),
                    Pos2::new(rect.right() - 4.0, rect.top() + 23.0),
                );
                painter.rect_filled(
                    pill_rect,
                    CornerRadius::same(4),
                    Color32::from_rgba_unmultiplied(10, 14, 22, 212),
                );
                painter.text(
                    Pos2::new(rect.right() - 10.0, rect.top() + 6.0),
                    egui::Align2::RIGHT_TOP,
                    text,
                    FontId::monospace(11.0),
                    Color32::from_rgb(255, 244, 180),
                );
            }
        }

        painter.rect_stroke(
            rect,
            CornerRadius::same(4),
            Stroke::new(1.0_f32, Color32::from_rgb(50, 62, 82)),
            StrokeKind::Inside,
        );
    }

    fn paint_spectrum_slice(&self, painter: egui::Painter, rect: Rect) {
        painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(12, 16, 24));
        painter.rect_stroke(
            rect,
            CornerRadius::same(4),
            Stroke::new(1.0_f32, Color32::from_rgb(46, 58, 76)),
            StrokeKind::Inside,
        );

        let slice = self.spectrogram.slice_spectrum_db(self.cursor_frame);
        let b0 = self.spectrogram.freq_to_bin(self.freq_min_khz * 1000.0);
        let b1 = self
            .spectrogram
            .freq_to_bin(self.freq_max_khz * 1000.0)
            .max(b0 + 2)
            .min(slice.len().saturating_sub(1));

        let mut prev: Option<Pos2> = None;
        let span = (b1 - b0).max(1);
        for b in b0..=b1 {
            let x = rect.left() + ((b - b0) as f32 / span as f32) * rect.width();
            let norm = ((slice[b] + 96.0) / 96.0).clamp(0.0, 1.0);
            let y = rect.bottom() - 4.0 - norm * (rect.height() - 10.0);
            let pt = Pos2::new(x, y);
            if let Some(p0) = prev {
                painter.line_segment(
                    [p0, pt],
                    Stroke::new(1.3_f32, Color32::from_rgb(112, 224, 196)),
                );
            }
            prev = Some(pt);
        }

        let axis_col = Color32::from_rgb(148, 166, 192);
        painter.text(
            Pos2::new(rect.left() + 5.0, rect.top() + 3.0),
            egui::Align2::LEFT_TOP,
            "0 dBFS",
            FontId::monospace(9.5),
            axis_col,
        );
        painter.text(
            Pos2::new(rect.left() + 5.0, rect.bottom() - 3.0),
            egui::Align2::LEFT_BOTTOM,
            "-96 dBFS",
            FontId::monospace(9.5),
            axis_col,
        );
        painter.text(
            Pos2::new(rect.right() - 5.0, rect.bottom() - 3.0),
            egui::Align2::RIGHT_BOTTOM,
            format!("{:.0}–{:.0} kHz", self.freq_min_khz, self.freq_max_khz),
            FontId::monospace(9.5),
            axis_col,
        );
    }

    fn render_about_modal(&mut self, ctx: &egui::Context) {
        let mut open = self.show_about_modal;
        egui::Window::new("About SonoWing v1.1.0")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(470.0)
            .show(ctx, |ui| {
                ui.heading("SonoWing v1.1.0");
                ui.label(
                    "Native safe-Rust bat echolocation and avian vocalization sonic/ultrasonic \
                     spectrogram, harmonic stack, MFCC/UMAP clustering, and GUANO v1.0 workstation.",
                );
                ui.add_space(6.0);
                ui.strong("Copyright CRV Science Network");
                ui.label(
                    "Licensed under GNU General Public License v3.0 or later (GPL-3.0-or-later). \
                     This program comes with ABSOLUTELY NO WARRANTY.",
                );
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.hyperlink_to("CRV Science Network", "https://crvscience.com");
                    ui.separator();
                    ui.hyperlink_to("CRV Science Apps Catalog", "https://crvscience.com/apps");
                });
            });
        self.show_about_modal = open;
    }

    fn render_reference_modal(&mut self, ctx: &egui::Context) {
        let mut open = self.show_reference_modal;
        egui::Window::new("20-Species Bat & Bird Acoustic Reference Key & Shortcuts (F1)")
            .open(&mut open)
            .default_width(780.0)
            .show(ctx, |ui| {
                ui.label("Shortcuts: Space = Play/Pause | Left/Right = Step Calls | 0 / Z = Reset Zoom | 1-3 = Audition Mode (TE10x/TE20x/Het) | Shift+Drag = Caliper | Ctrl+K = Command Palette | Esc = Close/Clear | F1 = Key | F5/F9 = Save/Load SQLite");
                ui.separator();
                egui::ScrollArea::vertical().max_height(420.0).show(ui, |ui| {
                    egui::Grid::new("ref_species_modal_grid")
                        .striped(true)
                        .num_columns(6)
                        .show(ui, |ui| {
                            for h in ["Code", "Species", "Domain", "Fc Mean (kHz)", "Dur (ms)", "Shape / Couplet"] {
                                ui.strong(h);
                            }
                            ui.end_row();
                            for sp in reference_species_catalog() {
                                ui.monospace(sp.code);
                                ui.label(format!("{} ({})", sp.common_name, sp.scientific_name));
                                ui.label(sp.domain.label());
                                ui.monospace(format!("{:.2} +/- {:.2}", sp.fc_mean_khz, sp.fc_sd_khz));
                                ui.monospace(format!("{:.1}", sp.dur_mean_ms));
                                ui.label(format!(
                                    "{} {}",
                                    sp.preferred_topology.code(),
                                    sp.sympatric_couplet.unwrap_or("")
                                ));
                                ui.end_row();
                            }
                        });
                });
            });
        self.show_reference_modal = open;
    }

    fn render_sessions_modal(&mut self, ctx: &egui::Context) {
        let mut open = self.show_sessions_modal;
        let mut chosen_id: Option<i64> = None;
        egui::Window::new("Saved SQLite WAL Bioacoustic Sessions (F9)")
            .open(&mut open)
            .default_width(660.0)
            .show(ctx, |ui| {
                if self.recent_sessions.is_empty() {
                    ui.label("No saved sessions yet — press F5 in the workstation to save one.");
                } else {
                    egui::ScrollArea::vertical().max_height(320.0).show(ui, |ui| {
                        egui::Grid::new("sqlite_sessions_grid")
                            .striped(true)
                            .num_columns(7)
                            .show(ui, |ui| {
                                for h in ["ID", "Slot", "Source", "Calls", "K*", "ACI / NDSI", "Action"] {
                                    ui.strong(h);
                                }
                                ui.end_row();
                                for s in &self.recent_sessions {
                                    ui.monospace(format!("#{}", s.id));
                                    ui.label(&s.slot_name);
                                    ui.label(&s.source_name);
                                    ui.monospace(format!("{}", s.call_count));
                                    ui.monospace(format!("{}", s.optimal_k));
                                    ui.monospace(format!("{:.1} / {:+.2}", s.aci, s.ndsi));
                                    if ui.button("Load").clicked() {
                                        chosen_id = Some(s.id);
                                    }
                                    ui.end_row();
                                }
                            });
                    });
                }
            });
        if let Some(id) = chosen_id {
            self.load_sqlite_session(id);
            ctx.request_repaint();
            open = false;
        }
        self.show_sessions_modal = open;
    }
}

/// Generate clean `1-2-5 * 10^n` axis tick values inside `[min_val, max_val]`.
pub fn nice_axis_ticks(min_val: f64, max_val: f64, target_ticks: usize) -> Vec<f64> {
    if !min_val.is_finite() || !max_val.is_finite() || max_val <= min_val {
        return Vec::new();
    }
    let span = max_val - min_val;
    let rough_step = span / (target_ticks.max(2) as f64);
    let mag = 10.0_f64.powf(rough_step.log10().floor());
    let norm = rough_step / mag;
    let nice_mult = if norm < 1.5 {
        1.0
    } else if norm < 3.0 {
        2.0
    } else if norm < 7.0 {
        5.0
    } else {
        10.0
    };
    let step = (nice_mult * mag).max(1e-9);
    let eps = step * 1e-6;
    let first = ((min_val - eps) / step).ceil() * step;
    let mut ticks = Vec::new();
    let mut v = first;
    for _ in 0..64 {
        if v > max_val + eps {
            break;
        }
        ticks.push(if v.abs() < eps { 0.0 } else { v });
        v += step;
    }
    ticks
}

/// Anchor-preserving zoom calculation keeping `anchor_frac` in `[0, 1]` at the same world coordinate.
pub fn zoom_range_anchored(
    cur_min: f64,
    cur_max: f64,
    bound_min: f64,
    bound_max: f64,
    anchor_frac: f64,
    factor: f64,
    min_span: f64,
) -> (f64, f64) {
    let total_span = (bound_max - bound_min).max(1e-9);
    let cur_span = (cur_max - cur_min).max(1e-9);
    let clamped_min_span = min_span.max(1e-9).min(total_span);
    let new_span = (cur_span * factor).clamp(clamped_min_span, total_span);
    let anchor = cur_min + anchor_frac.clamp(0.0, 1.0) * cur_span;
    let mut new_min = anchor - anchor_frac.clamp(0.0, 1.0) * new_span;
    let mut new_max = new_min + new_span;
    if new_min < bound_min {
        new_max += bound_min - new_min;
        new_min = bound_min;
    }
    if new_max > bound_max {
        new_min -= new_max - bound_max;
        new_max = bound_max;
    }
    (
        new_min.max(bound_min),
        new_max.min(bound_max).max(new_min.max(bound_min) + 1e-9),
    )
}

pub fn load_any_bioacoustic_path(path: &Path) -> Result<BioAcousticRecording, String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "zc" || ext == "zcf" {
        let seq = load_zc_dot_table(path)?;
        Ok(reconstruct_waveform_from_zc(&seq, 250_000))
    } else {
        load_wav_file(path)
    }
}

fn configure_dark_scientific_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = Color32::from_rgb(15, 19, 27);
    visuals.window_fill = Color32::from_rgb(18, 23, 33);
    ctx.set_visuals(visuals);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nice_axis_ticks_and_zoom_math_are_clean_and_bounded() {
        let khz_ticks = nice_axis_ticks(0.0, 125.0, 7);
        assert_eq!(
            khz_ticks,
            vec![0.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0]
        );

        let ms_ticks = nice_axis_ticks(0.0, 0.28, 8);
        assert_eq!(ms_ticks.len(), 6);
        assert!((ms_ticks[1] - 0.05).abs() < 1e-9);
        assert!((ms_ticks[5] - 0.25).abs() < 1e-9);

        // Anchor at 0.4 of [0.0, 1.0] (world = 0.4) with 0.5x zoom -> span 0.5, [0.2, 0.7]
        let (z0, z1) = zoom_range_anchored(0.0, 1.0, 0.0, 1.0, 0.4, 0.5, 0.01);
        assert!((z0 - 0.2).abs() < 1e-9 && (z1 - 0.7).abs() < 1e-9);
        let anchor_after = z0 + 0.4 * (z1 - z0);
        assert!((anchor_after - 0.4).abs() < 1e-9);

        // Zooming out past bounds clamps cleanly
        let (b0, b1) = zoom_range_anchored(0.1, 0.5, 0.0, 1.0, 0.2, 10.0, 0.01);
        assert_eq!((b0, b1), (0.0, 1.0));
    }

    #[test]
    fn guano_editor_draft_handles_multiline_notes_and_validation() {
        let mut g = GuanoMetadata::new_v1();
        g.samplerate_hz = Some(250_000);
        g.note = Some("Line 1\nLine 2".to_string());
        let text = g.to_guano_text();
        let reparsed = GuanoMetadata::parse_text(&text);
        assert_eq!(reparsed.note.as_deref(), Some("Line 1\nLine 2"));

        let mut draft = GuanoEditorDraft::from_guano(Some(&reparsed), 250_000, 0.28);
        assert_eq!(draft.note, "Line 1\nLine 2");
        draft.humidity_pct = "120.0".to_string();
        assert!(draft.to_guano(0.28).is_err());

        draft.humidity_pct = "68.5".to_string();
        draft.loc_lat = "44.5".to_string();
        draft.loc_lon = "".to_string();
        assert!(draft.to_guano(0.28).is_err());
    }

    #[test]
    fn resolved_export_dir_guards_empty_and_whitespace() {
        let tmp_db = std::env::temp_dir().join(format!(
            "sonowing_export_dir_test_{}.sqlite3",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp_db);
        let ctx = egui::Context::default();
        let mut app = SonoWingApp::new_headless(&ctx, None, true, tmp_db.clone());
        assert_eq!(app.resolved_export_dir(), PathBuf::from("exports"));

        app.export_dir_input = "".to_string();
        assert_eq!(app.resolved_export_dir(), PathBuf::from("."));

        app.export_dir_input = "   \t ".to_string();
        assert_eq!(app.resolved_export_dir(), PathBuf::from("."));

        app.export_dir_input = "  field_out  ".to_string();
        assert_eq!(app.resolved_export_dir(), PathBuf::from("field_out"));
        let _ = std::fs::remove_file(&tmp_db);
    }

    #[test]
    fn headless_escape_dismisses_modals_in_priority_order_and_renders_axis_labels() {
        let tmp_db = std::env::temp_dir().join(format!(
            "sonowing_modal_esc_test_{}.sqlite3",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp_db);
        let ctx = egui::Context::default();
        let mut app = SonoWingApp::new_headless(&ctx, None, true, tmp_db.clone());
        ctx.data_mut(|d| {
            d.insert_temp(
                egui::Id::new("sonowing_bottom_tab_v11"),
                BottomDockTab::MfccUmapClusters,
            );
        });

        let run_frame = |ctx: &egui::Context, app: &mut SonoWingApp, events: Vec<egui::Event>| {
            let raw = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1480.0, 920.0),
                )),
                events,
                ..Default::default()
            };
            ctx.run(raw, |c| app.ui_step(c))
        };

        let esc = || egui::Event::Key {
            key: egui::Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        };

        // Warm up frame and inspect spectrum slice & UMAP labels
        let _ = run_frame(&ctx, &mut app, vec![]);
        let out = run_frame(&ctx, &mut app, vec![]);
        let mut texts = Vec::new();
        fn walk(shape: &egui::Shape, out: &mut Vec<String>) {
            match shape {
                egui::Shape::Text(ts) => out.push(ts.galley.text().to_string()),
                egui::Shape::Vec(items) => {
                    for s in items {
                        walk(s, out);
                    }
                }
                _ => {}
            }
        }
        for cs in &out.shapes {
            walk(&cs.shape, &mut texts);
        }
        let joined = texts.join("\n");
        assert!(joined.contains("0 dBFS"), "Missing 0 dBFS label:\n{joined}");
        assert!(joined.contains("-96 dBFS"), "Missing -96 dBFS label:\n{joined}");
        assert!(joined.contains("UMAP-1"), "Missing UMAP-1 label:\n{joined}");
        assert!(joined.contains("UMAP-2"), "Missing UMAP-2 label:\n{joined}");

        // Priority order: show_about_modal -> show_reference_modal -> show_sessions_modal
        app.show_about_modal = true;
        app.show_reference_modal = true;
        app.show_sessions_modal = true;

        let _ = run_frame(&ctx, &mut app, vec![esc()]);
        assert!(!app.show_about_modal);
        assert!(app.show_reference_modal);
        assert!(app.show_sessions_modal);

        let _ = run_frame(&ctx, &mut app, vec![esc()]);
        assert!(!app.show_reference_modal);
        assert!(app.show_sessions_modal);

        let _ = run_frame(&ctx, &mut app, vec![esc()]);
        assert!(!app.show_sessions_modal);
        assert_eq!(app.stage, AppStage::Workstation);

        let _ = std::fs::remove_file(&tmp_db);
    }

    #[test]
    fn hotkeys_caliper_log_axis_and_256_lut_palettes() {
        let tmp_db = std::env::temp_dir().join(format!(
            "sonowing_ux_fidelity_test_{}.sqlite3",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp_db);
        let ctx = egui::Context::default();
        let mut app = SonoWingApp::new_headless(&ctx, None, true, tmp_db.clone());
        assert!(app.detected_calls.len() >= 2);

        let run_frame = |ctx: &egui::Context, app: &mut SonoWingApp, events: Vec<egui::Event>| {
            let raw = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1480.0, 920.0),
                )),
                events,
                ..Default::default()
            };
            ctx.run(raw, |c| app.ui_step(c))
        };
        let key_evt = |key: egui::Key| egui::Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        };

        // 1. Zoom in slightly, step calls with ArrowRight, and verify auto-centering + Z zoom reset
        app.view_start_s = 0.0;
        app.view_end_s = 0.05;
        app.selected_call_idx = Some(0);
        let _ = run_frame(&ctx, &mut app, vec![key_evt(egui::Key::ArrowRight)]);
        assert_eq!(app.selected_call_idx, Some(1));
        let ev1 = &app.detected_calls[1];
        let mid1 = 0.5 * (ev1.begin_time_s + ev1.end_time_s);
        assert!(
            mid1 >= app.view_start_s && mid1 <= app.view_end_s,
            "Stepped call midpoint {mid1} should be centered inside [{}, {}]",
            app.view_start_s,
            app.view_end_s
        );

        let _ = run_frame(&ctx, &mut app, vec![key_evt(egui::Key::Z)]);
        assert!((app.view_start_s).abs() < 1e-6);
        assert!((app.view_end_s - app.raw_recording.duration_s()).abs() < 1e-3);

        // 2. 1-3 audition mode switching
        let _ = run_frame(&ctx, &mut app, vec![key_evt(egui::Key::Num2)]);
        assert_eq!(app.audition_mode, AuditionMode::TimeExpansion20x);
        let _ = run_frame(&ctx, &mut app, vec![key_evt(egui::Key::Num3)]);
        assert!(matches!(app.audition_mode, AuditionMode::Heterodyne { .. }));
        let _ = run_frame(&ctx, &mut app, vec![key_evt(egui::Key::Num1)]);
        assert_eq!(app.audition_mode, AuditionMode::TimeExpansion10x);

        // 3. Shift-drag caliper measurement & Log-kHz mode & 256-entry LUT check
        app.caliper_start = Some((0.020, 35.0));
        app.caliper_end = Some((0.025, 55.0));
        let (dt_ms, f_lo, f_hi, slope, _, _) = app.caliper_summary().expect("caliper summary");
        assert!((dt_ms - 5.0).abs() < 1e-6);
        assert!((f_lo - 35.0).abs() < 1e-6 && (f_hi - 55.0).abs() < 1e-6);
        assert!((slope - 4.0).abs() < 1e-6);

        app.log_freq_axis = true;
        app.spec_dirty = true;
        let out_log = run_frame(&ctx, &mut app, vec![]);
        assert!(app.has_spec_texture());
        assert!(!out_log.shapes.is_empty());

        for pal in ColormapPalette::ALL {
            assert_eq!(pal.lut_256().len(), 256);
            let _ = pal.map_unit(0.0);
            let _ = pal.map_unit(0.5);
            let _ = pal.map_unit(1.0);
        }

        let _ = std::fs::remove_file(&tmp_db);
    }

    #[test]
    fn ctrl_k_command_palette_opens_filters_executes_and_escapes() {
        let tmp_db = std::env::temp_dir().join(format!(
            "sonowing_palette_nav_test_{}.sqlite3",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp_db);
        let ctx = egui::Context::default();
        let mut app = SonoWingApp::new_headless(&ctx, None, true, tmp_db.clone());

        let ctrl_k = egui::Event::Key {
            key: egui::Key::K,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::CTRL,
        };
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1480.0, 920.0),
                )),
                modifiers: egui::Modifiers::CTRL,
                events: vec![ctrl_k],
                ..Default::default()
            },
            |c| app.ui_step(c),
        );
        assert!(app.show_command_palette);

        app.command_palette_query = "B4".to_string();
        let filtered = app.filtered_palette_commands();
        assert!(!filtered.is_empty());
        assert!(filtered[0].0.contains("B4"));

        let enter = egui::Event::Key {
            key: egui::Key::Enter,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        };
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1480.0, 920.0),
                )),
                events: vec![enter],
                ..Default::default()
            },
            |c| app.ui_step(c),
        );
        assert!(!app.show_command_palette);
        assert_eq!(app.current_preset, Some(BuiltinPreset::B4RhfeHorseshoeCf));

        // Re-open and press Esc to dismiss
        let ctrl_k2 = egui::Event::Key {
            key: egui::Key::K,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::CTRL,
        };
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1480.0, 920.0),
                )),
                modifiers: egui::Modifiers::CTRL,
                events: vec![ctrl_k2],
                ..Default::default()
            },
            |c| app.ui_step(c),
        );
        assert!(app.show_command_palette);
        let esc = egui::Event::Key {
            key: egui::Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        };
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1480.0, 920.0),
                )),
                events: vec![esc],
                ..Default::default()
            },
            |c| app.ui_step(c),
        );
        assert!(!app.show_command_palette);

        let _ = std::fs::remove_file(&tmp_db);
    }

    #[test]
    fn ctrl_k_respects_wants_keyboard_input_guard() {
        let tmp_db = std::env::temp_dir().join(format!(
            "sonowing_palette_guard_test_{}.sqlite3",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp_db);
        let ctx = egui::Context::default();
        let mut app = SonoWingApp::new_headless(&ctx, None, true, tmp_db.clone());
        let text_id = egui::Id::new("sonowing_guard_text_input");
        let mut buf = String::new();
        let _ = ctx.run(egui::RawInput::default(), |c| {
            egui::CentralPanel::default().show(c, |ui| {
                ui.add(egui::TextEdit::singleline(&mut buf).id(text_id)).request_focus();
            });
        });
        assert!(ctx.wants_keyboard_input());
        let ctrl_k = egui::Event::Key {
            key: egui::Key::K,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::CTRL,
        };
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1480.0, 920.0),
                )),
                modifiers: egui::Modifiers::CTRL,
                events: vec![ctrl_k],
                ..Default::default()
            },
            |c| {
                egui::CentralPanel::default().show(c, |ui| {
                    ui.add(egui::TextEdit::singleline(&mut buf).id(text_id));
                });
                app.ui_step(c);
            },
        );
        assert!(!app.show_command_palette);
        let _ = std::fs::remove_file(&tmp_db);
    }

    #[test]
    fn palette_actions_switch_fft_modes_filters_and_export_classifier_diagnostic() {
        let tmp_db = std::env::temp_dir().join(format!(
            "sonowing_palette_actions_test_{}.sqlite3",
            std::process::id()
        ));
        let export_dir = std::env::temp_dir().join(format!(
            "sonowing_palette_diag_out_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp_db);
        let _ = std::fs::remove_dir_all(&export_dir);

        let ctx = egui::Context::default();
        let mut app = SonoWingApp::new_headless(&ctx, None, true, tmp_db.clone());
        app.export_dir_input = export_dir.display().to_string();

        app.execute_palette_action(SonoPaletteAction::StftBatCf);
        assert_eq!(app.stft_cfg.fft_size, 2048);
        assert_eq!(app.stft_cfg.hop_size, 128);

        app.execute_palette_action(SonoPaletteAction::ToggleBandpass);
        assert!(app.apply_bandpass);

        app.execute_palette_action(SonoPaletteAction::SetPalette(ColormapPalette::ViridisField));
        assert_eq!(app.palette, ColormapPalette::ViridisField);

        app.execute_palette_action(SonoPaletteAction::ExportClassifierDiagnostic);
        assert!(app.last_classifier_diag.is_some());
        assert!(export_dir.join("sonowing_classifier_diagnostic.json").exists());
        assert!(export_dir.join("sonowing_classifier_diagnostic.csv").exists());

        app.execute_palette_action(SonoPaletteAction::ExportInspectionJson);
        let insp_files: Vec<_> = std::fs::read_dir(&export_dir)
            .expect("read export_dir")
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with("_inspection.json"))
            .collect();
        assert_eq!(insp_files.len(), 1);

        let _ = std::fs::remove_dir_all(&export_dir);
        let _ = std::fs::remove_file(&tmp_db);
    }
}
