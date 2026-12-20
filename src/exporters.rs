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

//! Interoperable bioacoustic exporters (`v1.1.0`):
//! 1. Cornell Lab **Raven Pro 1.6 Selection Table (`.selections.txt` TSV)** preserving mandatory
//!    leftmost column order (`Selection`, `View`, `Channel`, `Begin Time (s)`, `End Time (s)`,
//!    `Low Freq (Hz)`, `High Freq (Hz)`), augmented with Harmonic `f0`/`HNR` and MFCC/UMAP cluster IDs.
//! 2. **NABat / SonoBat & Avian Pass/Pulse Summary RFC 4180 CSV** with call, harmonic, cluster, and soundscape summary rows.
//! 3. **SHA-256 Verified `.sonoworkset.json` Portable Session Envelope (`v1.1.0`, backward-compatible with `v1.0.0`)**.

use crate::call_extractor::{
    extract_calls, BehavioralPhase, DetectedCallEvent, DetectionMode, DetectorConfig, TaxonDomain,
};
use crate::dsp::{compute_stft, Spectrogram, StftConfig};
use crate::harmonic_tracker::HarmonicStackProfile;
use crate::mfcc_cluster::RepertoireClusterReport;
use crate::soundscape_indices::SoundscapeIndices;
use crate::synth_presets::{synthesize_preset, BuiltinPreset};
use crate::wav_guano::GuanoMetadata;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::Path;

pub fn format_raven_selection_table(
    source_file: &str,
    events: &[DetectedCallEvent],
    harmonics: &[HarmonicStackProfile],
    clusters: &RepertoireClusterReport,
) -> String {
    let mut out = String::new();
    out.push_str(
        "Selection\tView\tChannel\tBegin Time (s)\tEnd Time (s)\tLow Freq (Hz)\tHigh Freq (Hz)\t\
Delta Time (s)\tPeak Freq (Hz)\tFc (kHz)\tFk (kHz)\tSlope Char (kHz/ms)\tSNR (dB)\t\
Fundamental f0 (kHz)\tActive Harmonics\tDom Harmonic\tHNR (dB)\tMFCC Cluster\tUMAP X\tUMAP Y\t\
Domain\tTopology\tPhase\tSpecies Auto ID\tConfidence\tCouplet\tManual Vetted ID\tBegin File\n",
    );

    for (idx, ev) in events.iter().enumerate() {
        let sel = idx + 1;
        let begin_s = sanitize_finite(ev.begin_time_s);
        let end_s = sanitize_finite(ev.end_time_s.max(begin_s + 0.0001));
        let lo_hz = sanitize_finite(ev.f_min_khz * 1000.0);
        let hi_hz = sanitize_finite((ev.f_max_khz * 1000.0).max(lo_hz + 1.0));
        let dt_s = end_s - begin_s;
        let peak_hz = sanitize_finite(ev.f_peak_khz * 1000.0);
        let fc_khz = sanitize_finite(ev.f_char_khz);
        let fk_khz = sanitize_finite(ev.f_knee_khz);
        let sc = sanitize_finite(ev.slope_char_khz_per_ms);
        let snr = sanitize_finite(ev.snr_db as f64);

        let (f0_khz, h_cnt, dom_h, hnr_db) = harmonics
            .get(idx)
            .map(|h| {
                (
                    sanitize_finite(h.fundamental_f0_khz),
                    h.active_harmonic_count,
                    h.dominant_harmonic_order,
                    sanitize_finite(h.hnr_db as f64),
                )
            })
            .unwrap_or((fc_khz, 1, 1, 0.0));

        let (cid_str, ux, uy) = clusters
            .points
            .get(idx)
            .map(|pt| {
                (
                    format!("C{}", pt.cluster_id + 1),
                    sanitize_finite(pt.umap_x),
                    sanitize_finite(pt.umap_y),
                )
            })
            .unwrap_or_else(|| ("C1".to_string(), 0.0, 0.0));

        let auto_id = ev
            .top_matches
            .first()
            .map(|m| m.code.as_str())
            .unwrap_or("UNID");
        let conf = sanitize_finite(ev.primary_confidence());
        let couplet = ev.ambiguity_couplet.as_deref().unwrap_or("-");
        let manual = ev.manual_vetted_code.as_deref().unwrap_or("-");
        let clean_file = source_file.replace(['\t', '\r', '\n'], "_");

        out.push_str(&format!(
            "{sel}\tSpectrogram 1\t1\t{begin_s:.6}\t{end_s:.6}\t{lo_hz:.1}\t{hi_hz:.1}\t\
{dt_s:.6}\t{peak_hz:.1}\t{fc_khz:.3}\t{fk_khz:.3}\t{sc:.4}\t{snr:.2}\t\
{f0_khz:.3}\t{h_cnt}\t{dom_h}\t{hnr_db:.2}\t{cid_str}\t{ux:.4}\t{uy:.4}\t\
{}\t{}\t{}\t{auto_id}\t{conf:.4}\t{couplet}\t{manual}\t{clean_file}\n",
            ev.domain.label(),
            ev.topology.code(),
            ev.phase.label()
        ));
    }
    out
}

pub fn write_raven_selection_table(
    path: &Path,
    source_file: &str,
    events: &[DetectedCallEvent],
    harmonics: &[HarmonicStackProfile],
    clusters: &RepertoireClusterReport,
) -> io::Result<()> {
    fs::write(
        path,
        format_raven_selection_table(source_file, events, harmonics, clusters),
    )
}

pub fn format_calls_and_summary_csv(
    source_file: &str,
    sample_rate_hz: u32,
    events: &[DetectedCallEvent],
    harmonics: &[HarmonicStackProfile],
    clusters: &RepertoireClusterReport,
    indices: &SoundscapeIndices,
) -> String {
    let mut out = String::new();
    out.push_str(
        "record_type,source_file,sample_rate_hz,call_id,domain,begin_time_s,end_time_s,\
duration_ms,ipi_ms,calls_per_sec,f_max_khz,f_min_khz,f_peak_khz,f_char_khz,f_knee_khz,\
slope_init_khz_ms,slope_char_khz_ms,wiener_entropy,snr_db,f0_khz,active_harmonics,\
dominant_harmonic,hnr_db,mfcc_cluster,umap_x,umap_y,silhouette,topology,phase,\
auto_species_code,confidence,ambiguity_couplet,manual_vetted_code\r\n",
    );

    let mut bat_count = 0usize;
    let mut bird_count = 0usize;
    let mut buzz_count = 0usize;
    let mut species_counts: BTreeMap<String, usize> = BTreeMap::new();

    for (idx, ev) in events.iter().enumerate() {
        match ev.domain {
            TaxonDomain::BatChiroptera => bat_count += 1,
            TaxonDomain::BirdAves => bird_count += 1,
        }
        if ev.phase == BehavioralPhase::TerminalFeedingBuzz {
            buzz_count += 1;
        }
        *species_counts
            .entry(ev.primary_code().to_string())
            .or_insert(0) += 1;

        let ipi_str = ev.ipi_ms.map(|v| format!("{v:.2}")).unwrap_or_default();
        let cps_str = ev
            .calls_per_sec
            .map(|v| format!("{v:.2}"))
            .unwrap_or_default();
        let auto_code = ev
            .top_matches
            .first()
            .map(|m| m.code.as_str())
            .unwrap_or("UNID");

        let (f0_s, hc_s, dh_s, hnr_s) = harmonics
            .get(idx)
            .map(|h| {
                (
                    format!("{:.3}", h.fundamental_f0_khz),
                    h.active_harmonic_count.to_string(),
                    h.dominant_harmonic_order.to_string(),
                    format!("{:.2}", h.hnr_db),
                )
            })
            .unwrap_or_else(|| (format!("{:.3}", ev.f_char_khz), "1".into(), "1".into(), "0.00".into()));

        let (cl_s, ux_s, uy_s, sil_s) = clusters
            .points
            .get(idx)
            .map(|pt| {
                (
                    format!("C{}", pt.cluster_id + 1),
                    format!("{:.4}", pt.umap_x),
                    format!("{:.4}", pt.umap_y),
                    format!("{:.4}", pt.silhouette),
                )
            })
            .unwrap_or_else(|| ("C1".into(), "0.0000".into(), "0.0000".into(), "0.0000".into()));

        let cols = [
            "CALL_EVENT".to_string(),
            csv_escape(source_file),
            sample_rate_hz.to_string(),
            ev.id.to_string(),
            csv_escape(ev.domain.label()),
            format!("{:.6}", ev.begin_time_s),
            format!("{:.6}", ev.end_time_s),
            format!("{:.3}", ev.duration_ms),
            ipi_str,
            cps_str,
            format!("{:.3}", ev.f_max_khz),
            format!("{:.3}", ev.f_min_khz),
            format!("{:.3}", ev.f_peak_khz),
            format!("{:.3}", ev.f_char_khz),
            format!("{:.3}", ev.f_knee_khz),
            format!("{:.4}", ev.slope_init_khz_per_ms),
            format!("{:.4}", ev.slope_char_khz_per_ms),
            format!("{:.4}", ev.wiener_entropy),
            format!("{:.2}", ev.snr_db),
            f0_s,
            hc_s,
            dh_s,
            hnr_s,
            cl_s,
            ux_s,
            uy_s,
            sil_s,
            csv_escape(ev.topology.code()),
            csv_escape(ev.phase.label()),
            csv_escape(auto_code),
            format!("{:.4}", ev.primary_confidence()),
            csv_escape(ev.ambiguity_couplet.as_deref().unwrap_or("")),
            csv_escape(ev.manual_vetted_code.as_deref().unwrap_or("")),
        ];
        out.push_str(&cols.join(","));
        out.push_str("\r\n");
    }

    out.push_str(&format!(
        "SUMMARY_TOTALS,{},{},{},All_Taxa,,,{:.3},,,,,,,,,,,,,,,,K*={},,,{:.4},FeedingBuzz={},{},ALL,1.0000,,\r\n",
        csv_escape(source_file),
        sample_rate_hz,
        events.len(),
        events.iter().map(|e| e.duration_ms).sum::<f64>(),
        clusters.optimal_k,
        clusters.global_silhouette,
        buzz_count,
        format!("Bat={bat_count};Bird={bird_count}")
    ));

    for cl in &clusters.clusters {
        out.push_str(&format!(
            "SUMMARY_CLUSTER,{},{},{},MFCC_UMAP_Cluster,,,,,,,,,{:.3},,,,,,,,,,C{},{:.4},{:.4},{:.4},,,{},1.0000,,\r\n",
            csv_escape(source_file),
            sample_rate_hz,
            cl.member_count,
            cl.mean_fc_khz,
            cl.cluster_id + 1,
            cl.centroid_umap.0,
            cl.centroid_umap.1,
            cl.mean_silhouette,
            csv_escape(&cl.dominant_species)
        ));
    }

    for (spp, cnt) in &species_counts {
        out.push_str(&format!(
            "SUMMARY_SPECIES,{},{},{},Species_Count,,,,,,,,,,,,,,,,,,,,,,,,,{},,,\r\n",
            csv_escape(source_file),
            sample_rate_hz,
            cnt,
            csv_escape(spp)
        ));
    }

    out.push_str(&format!(
        "SUMMARY_SOUNDSCAPE,{},{},0,Ecoacoustic_Indices,,,,,,,,,,,,,{:.4},,,,,,,,,,,{},ACI={:.2};NDSI={:.4};BIO={:.2};ADI={:.4};AEI={:.4},,,\r\n",
        csv_escape(source_file),
        sample_rate_hz,
        indices.total_entropy_h,
        format!("UltraShare={:.3}", indices.ultrasonic_energy_fraction),
        indices.aci,
        indices.ndsi,
        indices.bio_index,
        indices.adi,
        indices.aei
    ));

    out
}

pub fn write_calls_csv(
    path: &Path,
    source_file: &str,
    sample_rate_hz: u32,
    events: &[DetectedCallEvent],
    harmonics: &[HarmonicStackProfile],
    clusters: &RepertoireClusterReport,
    indices: &SoundscapeIndices,
) -> io::Result<()> {
    fs::write(
        path,
        format_calls_and_summary_csv(
            source_file,
            sample_rate_hz,
            events,
            harmonics,
            clusters,
            indices,
        ),
    )
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorksetPayload {
    pub schema_version: String,
    pub source_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset_code: Option<String>,
    pub sample_rate_hz: u32,
    pub duration_s: f64,
    pub guano: Option<GuanoMetadata>,
    pub detected_calls: Vec<DetectedCallEvent>,
    #[serde(default)]
    pub harmonic_profiles: Vec<HarmonicStackProfile>,
    #[serde(default)]
    pub cluster_report: RepertoireClusterReport,
    pub soundscape_indices: SoundscapeIndices,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignedWorksetEnvelope {
    pub payload: WorksetPayload,
    pub sha256_hex: String,
}

impl SignedWorksetEnvelope {
    pub fn build(payload: WorksetPayload) -> Result<Self, String> {
        let raw =
            serde_json::to_string(&payload).map_err(|e| format!("JSON serialize error: {e}"))?;
        let normalized: WorksetPayload =
            serde_json::from_str(&raw).map_err(|e| format!("JSON normalize error: {e}"))?;
        let canonical = Self::canonical_payload_json(&normalized)?;
        let sha256_hex = sha256_string(&canonical);
        Ok(Self {
            payload: normalized,
            sha256_hex,
        })
    }

    pub fn verify(&self) -> Result<bool, String> {
        let canonical = Self::canonical_payload_json(&self.payload)?;
        Ok(sha256_string(&canonical) == self.sha256_hex)
    }

    pub fn save_to_file(&self, path: &Path) -> Result<(), String> {
        let value = serde_json::to_value(self)
            .map_err(|e| format!("JSON formatting error: {e}"))?;
        let pretty = serde_json::to_string_pretty(&value)
            .map_err(|e| format!("JSON formatting error: {e}"))?;
        fs::write(path, pretty)
            .map_err(|e| format!("Failed writing workset '{}': {e}", path.display()))
    }

    pub fn load_verified(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("Failed reading workset '{}': {e}", path.display()))?;
        let env: Self =
            serde_json::from_str(&text).map_err(|e| format!("Invalid workset JSON: {e}"))?;
        if !env.verify()? {
            return Err("Workset SHA-256 integrity verification failed".to_string());
        }
        Ok(env)
    }

    pub fn canonical_payload_json(payload: &WorksetPayload) -> Result<String, String> {
        let mut val =
            serde_json::to_value(payload).map_err(|e| format!("JSON serialize error: {e}"))?;
        canonicalize_json_value(&mut val);
        serde_json::to_string(&val).map_err(|e| format!("JSON serialize error: {e}"))
    }
}

fn canonicalize_json_value(v: &mut serde_json::Value) {
    match v {
        serde_json::Value::Number(num) => {
            if num.is_f64() {
                if let Some(f) = num.as_f64() {
                    if !f.is_finite() || f == 0.0 {
                        *num = serde_json::Number::from(0);
                    } else {
                        let rounded = format!("{f:.11e}");
                        if let Ok(r) = rounded.parse::<f64>() {
                            if let Some(rn) = serde_json::Number::from_f64(r) {
                                *num = rn;
                            }
                        }
                    }
                }
            }
        }
        serde_json::Value::Array(arr) => {
            for item in arr {
                canonicalize_json_value(item);
            }
        }
        serde_json::Value::Object(map) => {
            for val in map.values_mut() {
                canonicalize_json_value(val);
            }
        }
        _ => {}
    }
}

fn sha256_string(input: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(input.as_bytes());
    let digest = hasher.finalize();
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn sanitize_finite(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

pub fn csv_escape(field: &str) -> String {
    if field.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", field.replace('"', "\"\""))
    } else {
        field.to_string()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PresetSnrDiagnosticRow {
    pub preset_code: String,
    pub expected_species_codes: Vec<String>,
    pub snr_threshold_db: f32,
    pub sample_rate_hz: u32,
    pub detected_calls: usize,
    pub expected_hits: usize,
    pub misclassified_calls: usize,
    pub precision: f64,
    pub mean_call_snr_db: f64,
    pub mean_confidence: f64,
    pub top_predicted_code: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfusionMatrixCell {
    pub snr_threshold_db: f32,
    pub expected_group: String,
    pub predicted_code: String,
    pub count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchClassifierDiagnosticReport {
    pub schema_version: String,
    pub preset_count: usize,
    pub snr_thresholds_db: Vec<f32>,
    pub total_calls_evaluated: usize,
    pub overall_expected_hits: usize,
    pub overall_precision: f64,
    pub rows: Vec<PresetSnrDiagnosticRow>,
    pub confusion_matrix: Vec<ConfusionMatrixCell>,
}

/// Evaluates all 9 built-in calibrated acoustic presets (`B1..B4`, `A1..A4`, `M1`) across one or
/// more SNR trigger thresholds, building per-preset precision/SNR diagnostics and a confusion matrix.
pub fn evaluate_batch_classifier_diagnostic(
    snr_thresholds_db: &[f32],
) -> BatchClassifierDiagnosticReport {
    let thresholds: Vec<f32> = if snr_thresholds_db.is_empty() {
        vec![8.0, 12.0, 16.0, 20.0]
    } else {
        snr_thresholds_db
            .iter()
            .copied()
            .map(|v| v.clamp(4.0, 32.0))
            .collect()
    };

    let mut rows = Vec::new();
    let mut confusion_counts: BTreeMap<(String, String, String), (f32, usize)> = BTreeMap::new();
    let mut total_calls = 0usize;
    let mut total_hits = 0usize;

    for &snr_db in &thresholds {
        let snr_key = format!("{snr_db:.2}");
        for preset in BuiltinPreset::ALL {
            let rec = synthesize_preset(preset);
            let expected_codes: Vec<String> = rec
                .guano
                .as_ref()
                .map(|g| g.species_auto_id.clone())
                .unwrap_or_default();
            let expected_group = if expected_codes.is_empty() {
                preset.code().to_string()
            } else {
                expected_codes.join("+")
            };

            let stft_cfg = StftConfig {
                fft_size: if rec.sample_rate_hz >= 160_000 { 512 } else { 1024 },
                hop_size: if rec.sample_rate_hz >= 160_000 { 64 } else { 256 },
                ..Default::default()
            };
            let det_cfg = DetectorConfig {
                mode: DetectionMode::AutoWideband,
                snr_threshold_db: snr_db,
                ..Default::default()
            };
            let spec = compute_stft(&rec.samples, rec.sample_rate_hz, stft_cfg);
            let calls = extract_calls(&rec.samples, &spec, det_cfg);

            let mut expected_hits = 0usize;
            let mut snr_sum = 0.0_f64;
            let mut conf_sum = 0.0_f64;
            let mut pred_hist: BTreeMap<String, usize> = BTreeMap::new();

            for ev in &calls {
                let pred = ev.primary_code().to_string();
                let is_hit = expected_codes.iter().any(|c| c.eq_ignore_ascii_case(&pred));
                if is_hit {
                    expected_hits += 1;
                }
                snr_sum += sanitize_finite(ev.snr_db as f64);
                conf_sum += sanitize_finite(ev.primary_confidence());
                *pred_hist.entry(pred.clone()).or_insert(0) += 1;

                let cell = confusion_counts
                    .entry((snr_key.clone(), expected_group.clone(), pred))
                    .or_insert((snr_db, 0));
                cell.1 += 1;
            }

            let detected = calls.len();
            let misclassified = detected.saturating_sub(expected_hits);
            let precision = if detected > 0 {
                expected_hits as f64 / detected as f64
            } else {
                0.0
            };
            let mean_call_snr_db = if detected > 0 {
                snr_sum / detected as f64
            } else {
                0.0
            };
            let mean_confidence = if detected > 0 {
                conf_sum / detected as f64
            } else {
                0.0
            };
            let top_predicted_code = pred_hist
                .into_iter()
                .max_by_key(|(_, cnt)| *cnt)
                .map(|(code, _)| code)
                .unwrap_or_else(|| "NONE".to_string());

            total_calls += detected;
            total_hits += expected_hits;

            rows.push(PresetSnrDiagnosticRow {
                preset_code: preset.code().to_string(),
                expected_species_codes: expected_codes,
                snr_threshold_db: snr_db,
                sample_rate_hz: rec.sample_rate_hz,
                detected_calls: detected,
                expected_hits,
                misclassified_calls: misclassified,
                precision,
                mean_call_snr_db,
                mean_confidence,
                top_predicted_code,
            });
        }
    }

    let confusion_matrix = confusion_counts
        .into_iter()
        .map(|((_, expected_group, predicted_code), (snr_threshold_db, count))| {
            ConfusionMatrixCell {
                snr_threshold_db,
                expected_group,
                predicted_code,
                count,
            }
        })
        .collect();

    let overall_precision = if total_calls > 0 {
        total_hits as f64 / total_calls as f64
    } else {
        0.0
    };

    BatchClassifierDiagnosticReport {
        schema_version: "sonowing_classifier_diagnostic_v1".to_string(),
        preset_count: BuiltinPreset::ALL.len(),
        snr_thresholds_db: thresholds,
        total_calls_evaluated: total_calls,
        overall_expected_hits: total_hits,
        overall_precision,
        rows,
        confusion_matrix,
    }
}

/// Formats a [`BatchClassifierDiagnosticReport`] as an RFC 4180 CSV table (preset SNR rows + confusion-matrix rows).
pub fn format_classifier_diagnostic_csv(report: &BatchClassifierDiagnosticReport) -> String {
    let mut out = String::from(
        "record_type,snr_threshold_db,preset_or_expected,expected_species,predicted_code,sample_rate_hz,detected_or_count,expected_hits,misclassified_calls,precision,mean_call_snr_db,mean_confidence\r\n",
    );
    for r in &report.rows {
        let exp = r.expected_species_codes.join("+");
        out.push_str(&format!(
            "PRESET_SNR,{:.2},{},{},{},{},{},{},{},{:.4},{:.2},{:.4}\r\n",
            r.snr_threshold_db,
            csv_escape(&r.preset_code),
            csv_escape(&exp),
            csv_escape(&r.top_predicted_code),
            r.sample_rate_hz,
            r.detected_calls,
            r.expected_hits,
            r.misclassified_calls,
            r.precision,
            r.mean_call_snr_db,
            r.mean_confidence,
        ));
    }
    for c in &report.confusion_matrix {
        out.push_str(&format!(
            "CONFUSION_CELL,{:.2},{},{},{},0,{},0,0,0.0000,0.00,0.0000\r\n",
            c.snr_threshold_db,
            csv_escape(&c.expected_group),
            csv_escape(&c.expected_group),
            csv_escape(&c.predicted_code),
            c.count,
        ));
    }
    out
}

/// Evaluates and writes `sonowing_classifier_diagnostic.json` and `.csv` into `out_dir`.
pub fn export_classifier_diagnostic_files(
    out_dir: &Path,
    snr_thresholds_db: &[f32],
) -> Result<(std::path::PathBuf, std::path::PathBuf, BatchClassifierDiagnosticReport), String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("Failed creating diagnostic export dir: {e}"))?;
    let report = evaluate_batch_classifier_diagnostic(snr_thresholds_db);
    let json_path = out_dir.join("sonowing_classifier_diagnostic.json");
    let csv_path = out_dir.join("sonowing_classifier_diagnostic.csv");

    let json_txt = serde_json::to_string_pretty(&report)
        .map_err(|e| format!("Diagnostic JSON serialize error: {e}"))?;
    fs::write(&json_path, json_txt)
        .map_err(|e| format!("Write diagnostic JSON failed: {e}"))?;
    let csv_txt = format_classifier_diagnostic_csv(&report);
    fs::write(&csv_path, csv_txt)
        .map_err(|e| format!("Write diagnostic CSV failed: {e}"))?;

    Ok((json_path, csv_path, report))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CallSequenceBout {
    pub bout_id: usize,
    pub begin_time_s: f64,
    pub end_time_s: f64,
    pub duration_ms: f64,
    pub call_count: usize,
    pub mean_ipi_ms: Option<f64>,
    pub ipi_cv: Option<f64>,
    pub pulse_rate_hz: f64,
    pub has_feeding_buzz: bool,
    pub dominant_phase: String,
    pub dominant_species_code: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AcousticBandEnergyBudget {
    pub anthro_lt_2khz_share: f64,
    pub avian_2_to_12khz_share: f64,
    pub low_bat_16_to_60khz_share: f64,
    pub high_bat_gt_60khz_share: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuildBiodiversitySummary {
    pub bat_species_richness: usize,
    pub bird_species_richness: usize,
    pub total_species_richness: usize,
    pub shannon_diversity_h: f64,
    pub pielou_evenness_j: f64,
    pub overtone_dominant_share: f64,
    pub mean_hnr_db: f64,
    pub calls_per_minute: f64,
    pub mean_intercluster_umap_dist: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AtmosphericAcousticConditions {
    pub temperature_c: f64,
    pub relative_humidity_pct: f64,
    pub pressure_kpa: f64,
    pub bat_source_level_db_at_10cm: f64,
    pub bird_source_level_db_at_1m: f64,
    pub ambient_noise_floor_db: f64,
    pub min_detection_snr_db: f64,
}

impl Default for AtmosphericAcousticConditions {
    fn default() -> Self {
        Self {
            temperature_c: 20.0,
            relative_humidity_pct: 60.0,
            pressure_kpa: 101.325,
            bat_source_level_db_at_10cm: 110.0,
            bird_source_level_db_at_1m: 85.0,
            ambient_noise_floor_db: 25.0,
            min_detection_snr_db: 12.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CallDetectionRangeProfile {
    pub call_id: usize,
    pub species_code: String,
    pub domain: String,
    pub peak_freq_khz: f64,
    pub absorption_db_per_m: f64,
    pub attenuation_at_10m_db: f64,
    pub max_detection_range_m: f64,
    pub active_space_area_m2: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AtmosphericDetectionSummary {
    pub conditions: AtmosphericAcousticConditions,
    pub attenuation_4khz_db_per_m: f64,
    pub attenuation_20khz_db_per_m: f64,
    pub attenuation_40khz_db_per_m: f64,
    pub attenuation_80khz_db_per_m: f64,
    pub mean_detection_range_m: f64,
    pub min_detection_range_m: f64,
    pub max_detection_range_m: f64,
    pub bat_mean_range_m: Option<f64>,
    pub bird_mean_range_m: Option<f64>,
    pub call_profiles: Vec<CallDetectionRangeProfile>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CallKinematicsProfile {
    pub call_id: usize,
    pub species_code: String,
    pub domain: String,
    pub topology: String,
    pub duration_ms: f64,
    pub ipi_ms: Option<f64>,
    pub peak_freq_khz: f64,
    pub overlap_distance_m: f64,
    pub max_unambiguous_range_m: Option<f64>,
    pub overlap_free_window_m: Option<f64>,
    pub duty_cycle_pct: Option<f64>,
    pub doppler_sensitivity_khz_per_mps: f64,
    pub clutter_guild: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EcholocationKinematicsSummary {
    pub speed_of_sound_m_per_s: f64,
    pub bat_calls_analyzed: usize,
    pub mean_overlap_distance_m: f64,
    pub mean_max_unambiguous_range_m: Option<f64>,
    pub mean_overlap_free_window_m: Option<f64>,
    pub mean_duty_cycle_pct: Option<f64>,
    pub mean_doppler_sensitivity_khz_per_mps: f64,
    pub open_space_count: usize,
    pub edge_space_count: usize,
    pub narrow_space_count: usize,
    pub high_duty_cf_dsc_count: usize,
    pub dominant_foraging_guild: String,
    pub call_profiles: Vec<CallKinematicsProfile>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecordingInspectionReport {
    pub schema_version: String,
    pub source_name: String,
    pub sample_rate_hz: u32,
    pub nyquist_khz: f64,
    pub duration_s: f64,
    pub total_calls: usize,
    pub bat_calls: usize,
    pub bird_calls: usize,
    pub feeding_buzz_calls: usize,
    pub mean_ipi_ms: Option<f64>,
    pub ipi_cv: Option<f64>,
    pub mean_pulse_rate_hz: f64,
    pub bouts: Vec<CallSequenceBout>,
    pub band_energy_budget: AcousticBandEnergyBudget,
    pub guild_biodiversity: GuildBiodiversitySummary,
    pub atmospheric_detection: AtmosphericDetectionSummary,
    pub echolocation_kinematics: EcholocationKinematicsSummary,
    pub niche_partitioning: AcousticNicheOverlapSummary,
    pub prey_sonar: PreySonarSummary,
    pub guano: Option<GuanoMetadata>,
    pub soundscape_indices: SoundscapeIndices,
    pub cluster_report: RepertoireClusterReport,
    pub harmonic_profiles: Vec<HarmonicStackProfile>,
    pub detected_calls: Vec<DetectedCallEvent>,
}

fn mean_and_cv(vals: &[f64]) -> (Option<f64>, Option<f64>) {
    if vals.is_empty() {
        return (None, None);
    }
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    if vals.len() < 2 || mean <= 1e-9 {
        return (Some(mean), None);
    }
    let var = vals
        .iter()
        .map(|&v| (v - mean).powi(2))
        .sum::<f64>()
        / ((vals.len() - 1) as f64);
    (Some(mean), Some(var.sqrt() / mean))
}

/// Groups time-ordered call detections into foraging/vocalization bouts separated by at most
/// `max_gap_ms` silence, computing per-bout IPI statistics, CV, pulse repetition rate, and buzz flags.
pub fn analyze_call_bouts(
    events: &[DetectedCallEvent],
    max_gap_ms: f64,
) -> Vec<CallSequenceBout> {
    if events.is_empty() {
        return Vec::new();
    }
    let gap_limit_s = (max_gap_ms.max(25.0)) * 0.001;
    let mut sorted: Vec<&DetectedCallEvent> = events.iter().collect();
    sorted.sort_by(|a, b| a.begin_time_s.total_cmp(&b.begin_time_s));

    let mut groups: Vec<Vec<&DetectedCallEvent>> = Vec::new();
    let mut cur: Vec<&DetectedCallEvent> = vec![sorted[0]];
    for &ev in sorted.iter().skip(1) {
        let prev_end = cur.last().map(|p| p.end_time_s).unwrap_or(ev.begin_time_s);
        if ev.begin_time_s - prev_end <= gap_limit_s {
            cur.push(ev);
        } else {
            groups.push(cur);
            cur = vec![ev];
        }
    }
    groups.push(cur);

    groups
        .into_iter()
        .enumerate()
        .map(|(idx, grp)| {
            let begin_time_s = grp.first().map(|e| e.begin_time_s).unwrap_or(0.0);
            let end_time_s = grp
                .iter()
                .map(|e| e.end_time_s)
                .fold(begin_time_s, f64::max);
            let duration_ms = ((end_time_s - begin_time_s) * 1000.0).max(1.0);
            let mut ipis = Vec::with_capacity(grp.len().saturating_sub(1));
            for win in grp.windows(2) {
                let dt_ms = (win[1].begin_time_s - win[0].begin_time_s) * 1000.0;
                if dt_ms > 0.0 {
                    ipis.push(dt_ms);
                }
            }
            let (mean_ipi_ms, ipi_cv) = mean_and_cv(&ipis);
            let pulse_rate_hz = if grp.len() >= 2 && end_time_s > begin_time_s {
                (grp.len() as f64) / (end_time_s - begin_time_s)
            } else {
                0.0
            };
            let has_feeding_buzz = grp
                .iter()
                .any(|e| e.phase == BehavioralPhase::TerminalFeedingBuzz);

            let mut phase_counts: BTreeMap<String, usize> = BTreeMap::new();
            let mut spp_counts: BTreeMap<String, usize> = BTreeMap::new();
            for e in &grp {
                *phase_counts
                    .entry(e.phase.label().to_string())
                    .or_insert(0) += 1;
                *spp_counts
                    .entry(e.primary_code().to_string())
                    .or_insert(0) += 1;
            }
            let dominant_phase = phase_counts
                .into_iter()
                .max_by_key(|(_, c)| *c)
                .map(|(k, _)| k)
                .unwrap_or_else(|| "Unknown".to_string());
            let dominant_species_code = spp_counts
                .into_iter()
                .max_by_key(|(_, c)| *c)
                .map(|(k, _)| k)
                .unwrap_or_else(|| "UNID".to_string());

            CallSequenceBout {
                bout_id: idx + 1,
                begin_time_s,
                end_time_s,
                duration_ms,
                call_count: grp.len(),
                mean_ipi_ms,
                ipi_cv,
                pulse_rate_hz,
                has_feeding_buzz,
                dominant_phase,
                dominant_species_code,
            }
        })
        .collect()
}

/// Computes fractional spectral energy distribution across four bioacoustic / anthropogenic bands.
pub fn compute_acoustic_band_budget(spec: &Spectrogram) -> AcousticBandEnergyBudget {
    if spec.num_frames == 0 || spec.num_bins < 2 {
        return AcousticBandEnergyBudget {
            anthro_lt_2khz_share: 0.0,
            avian_2_to_12khz_share: 0.0,
            low_bat_16_to_60khz_share: 0.0,
            high_bat_gt_60khz_share: 0.0,
        };
    }
    let bin_hz = spec.sample_rate_hz as f64 / spec.fft_size as f64;
    let mut anthro = 0.0_f64;
    let mut avian = 0.0_f64;
    let mut low_bat = 0.0_f64;
    let mut high_bat = 0.0_f64;
    let mut total = 0.0_f64;

    for b in 1..spec.num_bins {
        let freq_hz = b as f64 * bin_hz;
        let mut p_sum = 0.0_f64;
        for f in 0..spec.num_frames {
            let m = spec.mag_grid[f * spec.num_bins + b] as f64;
            p_sum += m * m;
        }
        total += p_sum;
        if freq_hz < 2_000.0 {
            anthro += p_sum;
        } else if freq_hz <= 12_000.0 {
            avian += p_sum;
        } else if freq_hz >= 16_000.0 && freq_hz <= 60_000.0 {
            low_bat += p_sum;
        } else if freq_hz > 60_000.0 {
            high_bat += p_sum;
        }
    }

    if total <= 1e-20 {
        return AcousticBandEnergyBudget {
            anthro_lt_2khz_share: 0.0,
            avian_2_to_12khz_share: 0.0,
            low_bat_16_to_60khz_share: 0.0,
            high_bat_gt_60khz_share: 0.0,
        };
    }
    AcousticBandEnergyBudget {
        anthro_lt_2khz_share: (anthro / total).clamp(0.0, 1.0),
        avian_2_to_12khz_share: (avian / total).clamp(0.0, 1.0),
        low_bat_16_to_60khz_share: (low_bat / total).clamp(0.0, 1.0),
        high_bat_gt_60khz_share: (high_bat / total).clamp(0.0, 1.0),
    }
}

/// Computes taxonomic guild richness (`S`), Shannon diversity (`H'`), Pielou evenness (`J'`),
/// overtone-dominant (`>= 2f0`) call share, mean HNR, call rate, and UMAP cluster niche separation.
pub fn compute_guild_biodiversity(
    calls: &[DetectedCallEvent],
    harmonics: &[HarmonicStackProfile],
    clusters: &RepertoireClusterReport,
    duration_s: f64,
) -> GuildBiodiversitySummary {
    use std::collections::BTreeSet;

    let mut bat_species = BTreeSet::new();
    let mut bird_species = BTreeSet::new();
    let mut all_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut id_total = 0usize;

    for ev in calls {
        let code = ev.primary_code();
        if code.eq_ignore_ascii_case("UNID") || code.trim().is_empty() {
            continue;
        }
        match ev.domain {
            TaxonDomain::BatChiroptera => {
                bat_species.insert(code.to_string());
            }
            TaxonDomain::BirdAves => {
                bird_species.insert(code.to_string());
            }
        }
        *all_counts.entry(code.to_string()).or_insert(0) += 1;
        id_total += 1;
    }

    let total_species_richness = all_counts.len();
    let shannon_diversity_h = if id_total > 0 && total_species_richness > 0 {
        all_counts
            .values()
            .map(|&cnt| {
                let p = cnt as f64 / id_total as f64;
                if p > 0.0 {
                    -p * p.ln()
                } else {
                    0.0
                }
            })
            .sum::<f64>()
    } else {
        0.0
    };
    let pielou_evenness_j = if total_species_richness >= 2 {
        (shannon_diversity_h / (total_species_richness as f64).ln()).clamp(0.0, 1.0)
    } else if total_species_richness == 1 {
        1.0
    } else {
        0.0
    };

    let overtone_dominant_share = if harmonics.is_empty() {
        0.0
    } else {
        let over_cnt = harmonics
            .iter()
            .filter(|h| h.dominant_harmonic_order >= 2)
            .count();
        (over_cnt as f64 / harmonics.len() as f64).clamp(0.0, 1.0)
    };
    let mean_hnr_db = if harmonics.is_empty() {
        0.0
    } else {
        harmonics
            .iter()
            .map(|h| sanitize_finite(h.hnr_db as f64))
            .sum::<f64>()
            / harmonics.len() as f64
    };
    let calls_per_minute = if duration_s > 1e-6 {
        (calls.len() as f64 * 60.0) / duration_s
    } else {
        0.0
    };

    let mut pair_sum = 0.0_f64;
    let mut pair_cnt = 0usize;
    for i in 0..clusters.clusters.len() {
        for j in (i + 1)..clusters.clusters.len() {
            let (x1, y1) = clusters.clusters[i].centroid_umap;
            let (x2, y2) = clusters.clusters[j].centroid_umap;
            pair_sum += (x1 - x2).hypot(y1 - y2);
            pair_cnt += 1;
        }
    }
    let mean_intercluster_umap_dist = if pair_cnt > 0 {
        pair_sum / pair_cnt as f64
    } else {
        0.0
    };

    GuildBiodiversitySummary {
        bat_species_richness: bat_species.len(),
        bird_species_richness: bird_species.len(),
        total_species_richness,
        shannon_diversity_h,
        pielou_evenness_j,
        overtone_dominant_share,
        mean_hnr_db,
        calls_per_minute,
        mean_intercluster_umap_dist,
    }
}

/// Computes ISO 9613-1:1993 atmospheric sound attenuation coefficient `alpha` in `dB/m`
/// from frequency `freq_hz`, temperature `temp_c` (°C), relative humidity `rel_humidity_pct` (%),
/// and atmospheric pressure `pressure_kpa` (kPa).
pub fn iso9613_absorption_db_per_m(
    freq_hz: f64,
    temp_c: f64,
    rel_humidity_pct: f64,
    pressure_kpa: f64,
) -> f64 {
    let f = freq_hz.max(1.0);
    let t_k = (temp_c + 273.15).clamp(200.0, 340.0);
    let t0 = 293.15_f64;
    let t01 = 273.16_f64;
    let p_r = 101.325_f64;
    let p_ratio = (pressure_kpa / p_r).clamp(0.2, 2.0);
    let rh = rel_humidity_pct.clamp(0.0, 100.0);

    let c_sat = -6.8346 * (t01 / t_k).powf(1.261) + 4.6151;
    let p_sat_ratio = 10.0_f64.powf(c_sat);
    let h = rh * (p_sat_ratio / p_ratio);

    let f_ro = p_ratio * (24.0 + 4.04e4 * h * ((0.02 + h) / (0.391 + h)));
    let f_rn = p_ratio
        * (t_k / t0).powf(-0.5)
        * (9.0 + 280.0 * h * (-4.170 * ((t_k / t0).powf(-1.0 / 3.0) - 1.0)).exp());

    let term_classical = 1.84e-11 * (1.0 / p_ratio) * (t_k / t0).sqrt();
    let term_o2 =
        0.01275 * (-2239.1 / t_k).exp() / (f_ro + (f * f) / f_ro);
    let term_n2 =
        0.1068 * (-3352.0 / t_k).exp() / (f_rn + (f * f) / f_rn);

    let alpha = 8.686 * f * f * (term_classical + (t_k / t0).powf(-2.5) * (term_o2 + term_n2));
    if alpha.is_finite() && alpha >= 0.0 {
        alpha
    } else {
        0.0
    }
}

/// Solves spherical spreading + ISO 9613-1 atmospheric absorption for maximum detection distance `r` (m):
/// `20 * log10(r / r0) + alpha(f) * (r - r0) = max_transmission_loss_db`.
pub fn effective_detection_range_m(
    freq_hz: f64,
    source_level_db: f64,
    ref_dist_m: f64,
    noise_floor_db: f64,
    min_snr_db: f64,
    cond: &AtmosphericAcousticConditions,
) -> f64 {
    let r0 = ref_dist_m.max(0.05);
    let max_tl_db = source_level_db - noise_floor_db - min_snr_db;
    if max_tl_db <= 0.0 {
        return r0;
    }
    let alpha = iso9613_absorption_db_per_m(
        freq_hz,
        cond.temperature_c,
        cond.relative_humidity_pct,
        cond.pressure_kpa,
    );
    let mut lo = r0;
    let mut hi = (r0 * 10.0_f64.powf((max_tl_db / 20.0).min(5.0))).min(5000.0);
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        let tl = 20.0 * (mid / r0).log10() + alpha * (mid - r0);
        if tl < max_tl_db {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Computes ISO 9613-1 atmospheric absorption & effective active-space detection ranges across calls.
pub fn compute_atmospheric_detection_summary(
    calls: &[DetectedCallEvent],
    cond: &AtmosphericAcousticConditions,
) -> AtmosphericDetectionSummary {
    let att_4 = iso9613_absorption_db_per_m(
        4_000.0,
        cond.temperature_c,
        cond.relative_humidity_pct,
        cond.pressure_kpa,
    );
    let att_20 = iso9613_absorption_db_per_m(
        20_000.0,
        cond.temperature_c,
        cond.relative_humidity_pct,
        cond.pressure_kpa,
    );
    let att_40 = iso9613_absorption_db_per_m(
        40_000.0,
        cond.temperature_c,
        cond.relative_humidity_pct,
        cond.pressure_kpa,
    );
    let att_80 = iso9613_absorption_db_per_m(
        80_000.0,
        cond.temperature_c,
        cond.relative_humidity_pct,
        cond.pressure_kpa,
    );

    let mut profiles = Vec::with_capacity(calls.len());
    let mut sum_all = 0.0_f64;
    let mut min_r = f64::INFINITY;
    let mut max_r = 0.0_f64;
    let mut bat_sum = 0.0_f64;
    let mut bat_cnt = 0usize;
    let mut bird_sum = 0.0_f64;
    let mut bird_cnt = 0usize;

    for ev in calls {
        let freq_hz = (ev.f_peak_khz * 1000.0).max(100.0);
        let alpha = iso9613_absorption_db_per_m(
            freq_hz,
            cond.temperature_c,
            cond.relative_humidity_pct,
            cond.pressure_kpa,
        );
        let (sl, r0, domain_str) = match ev.domain {
            TaxonDomain::BatChiroptera => (cond.bat_source_level_db_at_10cm, 0.1, "Bat"),
            TaxonDomain::BirdAves => (cond.bird_source_level_db_at_1m, 1.0, "Bird"),
        };
        let r_max = effective_detection_range_m(
            freq_hz,
            sl,
            r0,
            cond.ambient_noise_floor_db,
            cond.min_detection_snr_db,
            cond,
        );
        let att_10m = 20.0 * (10.0 / r0).log10() + alpha * (10.0 - r0).max(0.0);
        let area_m2 = std::f64::consts::PI * r_max * r_max;

        sum_all += r_max;
        if r_max < min_r {
            min_r = r_max;
        }
        if r_max > max_r {
            max_r = r_max;
        }
        match ev.domain {
            TaxonDomain::BatChiroptera => {
                bat_sum += r_max;
                bat_cnt += 1;
            }
            TaxonDomain::BirdAves => {
                bird_sum += r_max;
                bird_cnt += 1;
            }
        }

        profiles.push(CallDetectionRangeProfile {
            call_id: ev.id,
            species_code: ev.primary_code().to_string(),
            domain: domain_str.to_string(),
            peak_freq_khz: ev.f_peak_khz,
            absorption_db_per_m: alpha,
            attenuation_at_10m_db: att_10m,
            max_detection_range_m: r_max,
            active_space_area_m2: area_m2,
        });
    }

    let mean_detection_range_m = if !profiles.is_empty() {
        sum_all / profiles.len() as f64
    } else {
        0.0
    };
    let min_detection_range_m = if min_r.is_finite() { min_r } else { 0.0 };

    AtmosphericDetectionSummary {
        conditions: cond.clone(),
        attenuation_4khz_db_per_m: att_4,
        attenuation_20khz_db_per_m: att_20,
        attenuation_40khz_db_per_m: att_40,
        attenuation_80khz_db_per_m: att_80,
        mean_detection_range_m,
        min_detection_range_m,
        max_detection_range_m: max_r,
        bat_mean_range_m: if bat_cnt > 0 {
            Some(bat_sum / bat_cnt as f64)
        } else {
            None
        },
        bird_mean_range_m: if bird_cnt > 0 {
            Some(bird_sum / bird_cnt as f64)
        } else {
            None
        },
        call_profiles: profiles,
    }
}

pub fn format_atmospheric_detection_csv(summary: &AtmosphericDetectionSummary) -> String {
    let mut out = String::from(
        "call_id,species_code,domain,peak_freq_khz,temp_c,rh_pct,absorption_db_per_m,attenuation_10m_db,max_detection_range_m,active_space_area_m2\r\n",
    );
    for p in &summary.call_profiles {
        out.push_str(&format!(
            "{},{},{},{:.3},{:.1},{:.1},{:.5},{:.2},{:.2},{:.1}\r\n",
            p.call_id,
            csv_escape(&p.species_code),
            csv_escape(&p.domain),
            p.peak_freq_khz,
            summary.conditions.temperature_c,
            summary.conditions.relative_humidity_pct,
            p.absorption_db_per_m,
            p.attenuation_at_10m_db,
            p.max_detection_range_m,
            p.active_space_area_m2,
        ));
    }
    out
}

pub fn export_atmospheric_detection_csv(
    path: &Path,
    summary: &AtmosphericDetectionSummary,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed creating atmospheric CSV directory: {e}"))?;
        }
    }
    fs::write(path, format_atmospheric_detection_csv(summary))
        .map_err(|e| format!("Write atmospheric CSV failed: {e}"))
}

/// Computes humid-air speed of sound `c(T, RH, P)` in m/s (Cramer 1993 / humid ideal-gas correction).
pub fn speed_of_sound_m_per_s(temp_c: f64, rh_pct: f64, pressure_kpa: f64) -> f64 {
    let t_c = temp_c.clamp(-40.0, 60.0);
    let t_k = t_c + 273.15;
    let rh = rh_pct.clamp(0.0, 100.0) / 100.0;
    let p_kpa = pressure_kpa.clamp(50.0, 120.0);
    // Magnus-Tetens saturation vapor pressure (kPa)
    let p_sat_kpa = 0.61094 * ((17.625 * t_c) / (t_c + 243.04)).exp();
    let x_v = (rh * p_sat_kpa / p_kpa).clamp(0.0, 0.15);
    let c_dry = 331.3 * (t_k / 273.15).sqrt();
    c_dry * (1.0 + 0.16 * x_v)
}

/// Evaluates Schnitzler & Kalko (2001) / Holderied & von Helversen (2003) echolocation kinematics:
/// pulse-echo overlap zone `R_overlap = c*d/2`, maximum unambiguous range `R_max = c*IPI/2`,
/// Overlap-Free Window (OFW), acoustic duty cycle, two-way Doppler sensitivity `2*f_peak/c`,
/// and foraging clutter-tolerance guild classification.
pub fn compute_echolocation_kinematics(
    calls: &[DetectedCallEvent],
    cond: &AtmosphericAcousticConditions,
) -> EcholocationKinematicsSummary {
    use crate::call_extractor::CallShapeTopology;

    let c = speed_of_sound_m_per_s(cond.temperature_c, cond.relative_humidity_pct, cond.pressure_kpa);
    let mut profiles = Vec::with_capacity(calls.len());

    let mut bat_count = 0usize;
    let mut sum_overlap = 0.0f64;
    let mut sum_rmax = 0.0f64;
    let mut rmax_cnt = 0usize;
    let mut sum_ofw = 0.0f64;
    let mut ofw_cnt = 0usize;
    let mut sum_duty = 0.0f64;
    let mut duty_cnt = 0usize;
    let mut sum_doppler = 0.0f64;

    let mut open_space_count = 0usize;
    let mut edge_space_count = 0usize;
    let mut narrow_space_count = 0usize;
    let mut high_duty_cf_dsc_count = 0usize;

    for ev in calls {
        let dur_s = (ev.duration_ms.max(0.1)) * 0.001;
        let overlap_m = 0.5 * c * dur_s;
        let max_unamb_m = ev
            .ipi_ms
            .filter(|&ipi| ipi > 0.5)
            .map(|ipi| 0.5 * c * (ipi * 0.001));
        let ofw_m = max_unamb_m.map(|rm| (rm - overlap_m).max(0.0));
        let duty_pct = ev
            .ipi_ms
            .filter(|&ipi| ipi > 0.5)
            .map(|ipi| ((ev.duration_ms / ipi) * 100.0).clamp(0.0, 100.0));
        // Two-way Doppler shift sensitivity (kHz per m/s of target/flight velocity)
        let doppler_khz_per_mps = (2.0 * ev.f_peak_khz) / c.max(100.0);

        let domain_str = match ev.domain {
            TaxonDomain::BatChiroptera => "Bat",
            TaxonDomain::BirdAves => "Bird",
        };

        let clutter_guild = if ev.domain == TaxonDomain::BirdAves {
            "Avian Vocalization".to_string()
        } else {
            bat_count += 1;
            sum_overlap += overlap_m;
            sum_doppler += doppler_khz_per_mps;
            if let Some(rm) = max_unamb_m {
                sum_rmax += rm;
                rmax_cnt += 1;
            }
            if let Some(ofw) = ofw_m {
                sum_ofw += ofw;
                ofw_cnt += 1;
            }
            if let Some(dc) = duty_pct {
                sum_duty += dc;
                duty_cnt += 1;
            }

            let is_high_duty_cf = ev.topology == CallShapeTopology::FmCfFm
                || duty_pct.map(|dc| dc >= 35.0).unwrap_or(false);
            if is_high_duty_cf {
                high_duty_cf_dsc_count += 1;
                "High-Duty CF-FM (DSC)".to_string()
            } else if overlap_m > 2.0 {
                open_space_count += 1;
                "Open Space".to_string()
            } else if overlap_m >= 0.85 {
                edge_space_count += 1;
                "Edge Space".to_string()
            } else {
                narrow_space_count += 1;
                "Narrow / Clutter Space".to_string()
            }
        };

        profiles.push(CallKinematicsProfile {
            call_id: ev.id,
            species_code: ev.primary_code().to_string(),
            domain: domain_str.to_string(),
            topology: ev.topology.code().to_string(),
            duration_ms: ev.duration_ms,
            ipi_ms: ev.ipi_ms,
            peak_freq_khz: ev.f_peak_khz,
            overlap_distance_m: overlap_m,
            max_unambiguous_range_m: max_unamb_m,
            overlap_free_window_m: ofw_m,
            duty_cycle_pct: duty_pct,
            doppler_sensitivity_khz_per_mps: doppler_khz_per_mps,
            clutter_guild,
        });
    }

    let dominant_foraging_guild = if bat_count == 0 {
        if calls.is_empty() {
            "No Calls".to_string()
        } else {
            "Avian-Dominated".to_string()
        }
    } else {
        let counts = [
            ("High-Duty CF-FM (DSC)", high_duty_cf_dsc_count),
            ("Open Space", open_space_count),
            ("Edge Space", edge_space_count),
            ("Narrow / Clutter Space", narrow_space_count),
        ];
        counts
            .into_iter()
            .max_by_key(|&(_, n)| n)
            .map(|(label, _)| label.to_string())
            .unwrap_or_else(|| "Edge Space".to_string())
    };

    EcholocationKinematicsSummary {
        speed_of_sound_m_per_s: c,
        bat_calls_analyzed: bat_count,
        mean_overlap_distance_m: if bat_count > 0 {
            sum_overlap / bat_count as f64
        } else {
            0.0
        },
        mean_max_unambiguous_range_m: if rmax_cnt > 0 {
            Some(sum_rmax / rmax_cnt as f64)
        } else {
            None
        },
        mean_overlap_free_window_m: if ofw_cnt > 0 {
            Some(sum_ofw / ofw_cnt as f64)
        } else {
            None
        },
        mean_duty_cycle_pct: if duty_cnt > 0 {
            Some(sum_duty / duty_cnt as f64)
        } else {
            None
        },
        mean_doppler_sensitivity_khz_per_mps: if bat_count > 0 {
            sum_doppler / bat_count as f64
        } else {
            0.0
        },
        open_space_count,
        edge_space_count,
        narrow_space_count,
        high_duty_cf_dsc_count,
        dominant_foraging_guild,
        call_profiles: profiles,
    }
}

pub fn format_echolocation_kinematics_csv(summary: &EcholocationKinematicsSummary) -> String {
    let mut out = String::from(
        "call_id,species_code,domain,topology,duration_ms,ipi_ms,peak_freq_khz,sound_speed_mps,overlap_distance_m,max_unambiguous_range_m,overlap_free_window_m,duty_cycle_pct,doppler_khz_per_mps,clutter_guild\r\n",
    );
    for p in &summary.call_profiles {
        let ipi_str = p
            .ipi_ms
            .map(|v| format!("{v:.2}"))
            .unwrap_or_default();
        let rmax_str = p
            .max_unambiguous_range_m
            .map(|v| format!("{v:.2}"))
            .unwrap_or_default();
        let ofw_str = p
            .overlap_free_window_m
            .map(|v| format!("{v:.2}"))
            .unwrap_or_default();
        let dc_str = p
            .duty_cycle_pct
            .map(|v| format!("{v:.2}"))
            .unwrap_or_default();
        out.push_str(&format!(
            "{},{},{},{},{:.2},{},{:.3},{:.2},{:.3},{},{},{},{:.4},{}\r\n",
            p.call_id,
            csv_escape(&p.species_code),
            csv_escape(&p.domain),
            csv_escape(&p.topology),
            p.duration_ms,
            ipi_str,
            p.peak_freq_khz,
            summary.speed_of_sound_m_per_s,
            p.overlap_distance_m,
            rmax_str,
            ofw_str,
            dc_str,
            p.doppler_sensitivity_khz_per_mps,
            csv_escape(&p.clutter_guild),
        ));
    }
    out
}

pub fn export_echolocation_kinematics_csv(
    path: &Path,
    summary: &EcholocationKinematicsSummary,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed creating kinematics CSV directory: {e}"))?;
        }
    }
    fs::write(path, format_echolocation_kinematics_csv(summary))
        .map_err(|e| format!("Write kinematics CSV failed: {e}"))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaxonAcousticNicheProfile {
    pub species_code: String,
    pub domain: String,
    pub call_count: usize,
    pub mean_f_peak_khz: f64,
    pub min_f_khz: f64,
    pub max_f_khz: f64,
    pub mean_bandwidth_khz: f64,
    pub mean_duration_ms: f64,
    /// Time-Bandwidth Product (`TBP = BW_hz * duration_s`), bounded below by Gabor limit `1/(4*pi) ~ 0.0796`.
    pub mean_time_bandwidth_product: f64,
    /// Mean octave span (`log2(f_max / f_min)`), quantifying FM sweep modulation breadth.
    pub mean_octave_span: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaxonNicheOverlapPair {
    pub taxon_a: String,
    pub taxon_b: String,
    pub spectral_jaccard: f64,
    /// Pianka's symmetric niche overlap index `O_jk = sum(p_i q_i) / sqrt(sum p_i^2 * sum q_i^2)` in `[0, 1]`.
    pub pianka_overlap_o_jk: f64,
    /// Fraction of calls from either taxon occurring within `<= 150 ms` of the other taxon.
    pub temporal_cooccurrence_rate: f64,
    /// Combined spectral-temporal jamming risk (`pianka_overlap_o_jk * (0.35 + 0.65 * temporal_cooccurrence_rate)`).
    pub jamming_risk_score: f64,
    pub partition_regime: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AcousticNicheOverlapSummary {
    pub taxon_count: usize,
    pub pair_count: usize,
    pub mean_pianka_overlap: f64,
    /// Acoustic Niche Partitioning Index (`1.0 - mean_pianka_overlap` in `[0, 1]`).
    pub spectral_partitioning_index: f64,
    pub mean_time_bandwidth_product: f64,
    pub jamming_risk_pairs: usize,
    pub taxon_niches: Vec<TaxonAcousticNicheProfile>,
    pub pairwise_overlaps: Vec<TaxonNicheOverlapPair>,
}

/// Computes Pianka's (1973) symmetric niche overlap index `O_jk` in `[0, 1]` between two
/// non-negative resource utilization vectors (e.g., spectral-bin occupancy profiles).
pub fn pianka_niche_overlap(p: &[f64], q: &[f64]) -> f64 {
    let n = p.len().min(q.len());
    if n == 0 {
        return 0.0;
    }
    let mut num = 0.0_f64;
    let mut p2 = 0.0_f64;
    let mut q2 = 0.0_f64;
    for i in 0..n {
        let pi = p[i].max(0.0);
        let qi = q[i].max(0.0);
        num += pi * qi;
        p2 += pi * pi;
        q2 += qi * qi;
    }
    let denom = (p2 * q2).sqrt();
    if denom > 1e-15 {
        (num / denom).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Evaluates Krause (1993) Acoustic Niche Partitioning, Pianka (1973) spectral overlap `O_jk`,
/// Gabor Time-Bandwidth Product (`TBP = BW_hz * dur_s`), and temporal jamming-avoidance risk
/// across all detected taxonomic groups.
pub fn compute_acoustic_niche_partitioning(
    calls: &[DetectedCallEvent],
) -> AcousticNicheOverlapSummary {
    if calls.is_empty() {
        return AcousticNicheOverlapSummary {
            taxon_count: 0,
            pair_count: 0,
            mean_pianka_overlap: 0.0,
            spectral_partitioning_index: 1.0,
            mean_time_bandwidth_product: 0.0,
            jamming_risk_pairs: 0,
            taxon_niches: Vec::new(),
            pairwise_overlaps: Vec::new(),
        };
    }

    let mut groups: BTreeMap<String, Vec<&DetectedCallEvent>> = BTreeMap::new();
    let mut global_f_min = f64::INFINITY;
    let mut global_f_max = 0.0_f64;
    let mut global_tbp_sum = 0.0_f64;

    for ev in calls {
        let code = ev.primary_code().to_string();
        groups.entry(code).or_default().push(ev);
        let lo = ev.f_min_khz.min(ev.f_max_khz).max(0.05);
        let hi = ev.f_max_khz.max(ev.f_min_khz).max(lo + 0.05);
        global_f_min = global_f_min.min(lo);
        global_f_max = global_f_max.max(hi);
        let bw_hz = (ev.bandwidth_khz.max(hi - lo) * 1_000.0).max(50.0);
        let dur_s = (ev.duration_ms * 0.001).max(1e-4);
        global_tbp_sum += bw_hz * dur_s;
    }

    let mean_time_bandwidth_product = global_tbp_sum / (calls.len() as f64);

    // 32 log-spaced spectral niche bins spanning [global_f_min, global_f_max]
    const NUM_NICHE_BINS: usize = 32;
    let log_lo = global_f_min.max(0.05).ln();
    let log_hi = (global_f_max.max(global_f_min + 0.1)).ln();
    let log_span = (log_hi - log_lo).max(1e-6);

    let mut taxon_niches = Vec::with_capacity(groups.len());
    let mut taxon_hists: Vec<(String, [f64; NUM_NICHE_BINS], f64, f64, Vec<(f64, f64)>)> =
        Vec::with_capacity(groups.len());

    for (code, evs) in &groups {
        let cnt = evs.len();
        let n_f = cnt as f64;
        let mut sum_fpeak = 0.0_f64;
        let mut min_f = f64::INFINITY;
        let mut max_f = 0.0_f64;
        let mut sum_bw = 0.0_f64;
        let mut sum_dur = 0.0_f64;
        let mut sum_tbp = 0.0_f64;
        let mut sum_oct = 0.0_f64;
        let mut bat_n = 0usize;
        let mut hist = [0.0_f64; NUM_NICHE_BINS];
        let mut intervals = Vec::with_capacity(cnt);

        for ev in evs {
            let lo = ev.f_min_khz.min(ev.f_max_khz).max(0.05);
            let hi = ev.f_max_khz.max(ev.f_min_khz).max(lo + 0.05);
            let bw_khz = ev.bandwidth_khz.max(hi - lo).max(0.05);
            sum_fpeak += ev.f_peak_khz;
            min_f = min_f.min(lo);
            max_f = max_f.max(hi);
            sum_bw += bw_khz;
            sum_dur += ev.duration_ms;
            sum_tbp += (bw_khz * 1_000.0) * (ev.duration_ms * 0.001).max(1e-4);
            sum_oct += (hi / lo).max(1.0).log2();
            if ev.domain == TaxonDomain::BatChiroptera {
                bat_n += 1;
            }
            intervals.push((ev.begin_time_s, ev.end_time_s));

            let b0 = ((((lo.ln() - log_lo) / log_span) * (NUM_NICHE_BINS as f64)).floor() as isize)
                .clamp(0, (NUM_NICHE_BINS - 1) as isize) as usize;
            let b1 = ((((hi.ln() - log_lo) / log_span) * (NUM_NICHE_BINS as f64)).floor() as isize)
                .clamp(0, (NUM_NICHE_BINS - 1) as isize) as usize;
            let span_bins = (b1.saturating_sub(b0) + 1) as f64;
            for b in b0..=b1 {
                hist[b] += 1.0 / span_bins;
            }
        }

        let h_sum: f64 = hist.iter().sum();
        if h_sum > 1e-12 {
            for v in &mut hist {
                *v /= h_sum;
            }
        }

        let domain = if bat_n * 2 >= cnt {
            "Chiroptera".to_string()
        } else {
            "Aves".to_string()
        };

        taxon_niches.push(TaxonAcousticNicheProfile {
            species_code: code.clone(),
            domain,
            call_count: cnt,
            mean_f_peak_khz: sum_fpeak / n_f,
            min_f_khz: min_f,
            max_f_khz: max_f,
            mean_bandwidth_khz: sum_bw / n_f,
            mean_duration_ms: sum_dur / n_f,
            mean_time_bandwidth_product: sum_tbp / n_f,
            mean_octave_span: sum_oct / n_f,
        });
        taxon_hists.push((code.clone(), hist, min_f, max_f, intervals));
    }

    let mut pairwise_overlaps = Vec::new();
    let mut pianka_sum = 0.0_f64;
    let mut jamming_risk_pairs = 0usize;

    for i in 0..taxon_hists.len() {
        for j in (i + 1)..taxon_hists.len() {
            let (ref code_a, ref hist_a, min_a, max_a, ref int_a) = taxon_hists[i];
            let (ref code_b, ref hist_b, min_b, max_b, ref int_b) = taxon_hists[j];

            let inter_lo = min_a.max(min_b);
            let inter_hi = max_a.min(max_b);
            let inter_w = (inter_hi - inter_lo).max(0.0);
            let union_w = (max_a.max(max_b) - min_a.min(min_b)).max(1e-6);
            let spectral_jaccard = (inter_w / union_w).clamp(0.0, 1.0);

            let pianka = pianka_niche_overlap(hist_a, hist_b);

            // Temporal co-occurrence within 150 ms window
            let prox_s = 0.150_f64;
            let near_a = int_a
                .iter()
                .filter(|&&(a0, a1)| {
                    int_b
                        .iter()
                        .any(|&(b0, b1)| a0 <= b1 + prox_s && b0 <= a1 + prox_s)
                })
                .count();
            let near_b = int_b
                .iter()
                .filter(|&&(b0, b1)| {
                    int_a
                        .iter()
                        .any(|&(a0, a1)| b0 <= a1 + prox_s && a0 <= b1 + prox_s)
                })
                .count();
            let denom_calls = (int_a.len() + int_b.len()).max(1) as f64;
            let temporal_cooccurrence_rate = ((near_a + near_b) as f64 / denom_calls).clamp(0.0, 1.0);

            let jamming_risk_score =
                (pianka * (0.35 + 0.65 * temporal_cooccurrence_rate)).clamp(0.0, 1.0);
            let partition_regime = if jamming_risk_score >= 0.45 {
                jamming_risk_pairs += 1;
                "Jamming Risk (JAR)".to_string()
            } else if pianka >= 0.25 {
                "Moderate Overlap".to_string()
            } else {
                "Partitioned".to_string()
            };

            pianka_sum += pianka;
            pairwise_overlaps.push(TaxonNicheOverlapPair {
                taxon_a: code_a.clone(),
                taxon_b: code_b.clone(),
                spectral_jaccard,
                pianka_overlap_o_jk: pianka,
                temporal_cooccurrence_rate,
                jamming_risk_score,
                partition_regime,
            });
        }
    }

    let pair_count = pairwise_overlaps.len();
    let mean_pianka_overlap = if pair_count > 0 {
        (pianka_sum / pair_count as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let spectral_partitioning_index = (1.0 - mean_pianka_overlap).clamp(0.0, 1.0);

    AcousticNicheOverlapSummary {
        taxon_count: taxon_niches.len(),
        pair_count,
        mean_pianka_overlap,
        spectral_partitioning_index,
        mean_time_bandwidth_product,
        jamming_risk_pairs,
        taxon_niches,
        pairwise_overlaps,
    }
}

pub fn format_acoustic_niche_csv(summary: &AcousticNicheOverlapSummary) -> String {
    let mut out = String::from(
        "record_type,taxon_a,taxon_b_or_domain,calls_or_pairs,f_min_or_jaccard,f_max_or_pianka,mean_bw_or_cooccur,mean_dur_or_jar_risk,mean_tbp_or_part_idx,octave_span_or_regime\r\n",
    );
    out.push_str(&format!(
        "SUMMARY,COMMUNITY,ALL,{},{:.4},{:.4},{:.4},{},{:.3},{:.4}\r\n",
        summary.taxon_count,
        summary.mean_pianka_overlap,
        summary.spectral_partitioning_index,
        summary.mean_time_bandwidth_product,
        summary.jamming_risk_pairs,
        summary.mean_time_bandwidth_product,
        summary.spectral_partitioning_index,
    ));
    for t in &summary.taxon_niches {
        out.push_str(&format!(
            "TAXON,{},{},{},{:.3},{:.3},{:.3},{:.2},{:.3},{:.3}\r\n",
            csv_escape(&t.species_code),
            csv_escape(&t.domain),
            t.call_count,
            t.min_f_khz,
            t.max_f_khz,
            t.mean_bandwidth_khz,
            t.mean_duration_ms,
            t.mean_time_bandwidth_product,
            t.mean_octave_span,
        ));
    }
    for p in &summary.pairwise_overlaps {
        out.push_str(&format!(
            "PAIR,{},{},1,{:.4},{:.4},{:.4},{:.4},{:.4},{}\r\n",
            csv_escape(&p.taxon_a),
            csv_escape(&p.taxon_b),
            p.spectral_jaccard,
            p.pianka_overlap_o_jk,
            p.temporal_cooccurrence_rate,
            p.jamming_risk_score,
            1.0 - p.pianka_overlap_o_jk,
            csv_escape(&p.partition_regime),
        ));
    }
    out
}

pub fn export_acoustic_niche_csv(
    path: &Path,
    summary: &AcousticNicheOverlapSummary,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed creating acoustic niche CSV directory: {e}"))?;
        }
    }
    fs::write(path, format_acoustic_niche_csv(summary))
        .map_err(|e| format!("Write acoustic niche CSV failed: {e}"))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CallPreySonarProfile {
    pub call_id: usize,
    pub species_code: String,
    pub domain: String,
    pub peak_freq_khz: f64,
    pub wavelength_mm: f64,
    pub rayleigh_cutoff_diam_mm: f64,
    pub absorption_db_per_m: f64,
    pub small_midge_ts_db: f64,
    pub medium_moth_ts_db: f64,
    pub large_beetle_ts_db: f64,
    pub small_midge_range_m: f64,
    pub medium_moth_range_m: f64,
    pub large_beetle_range_m: f64,
    pub overlap_distance_m: f64,
    pub moth_overlap_margin_m: f64,
    pub moth_reaction_time_ms: f64,
    pub moth_scattering_regime: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreySonarSummary {
    pub hearing_threshold_db_spl: f64,
    pub reference_source_level_db_spl: f64,
    pub flight_speed_mps: f64,
    pub bat_calls_analyzed: usize,
    pub mean_small_midge_range_m: f64,
    pub mean_medium_moth_range_m: f64,
    pub mean_large_beetle_range_m: f64,
    pub max_medium_moth_range_m: f64,
    pub mean_rayleigh_cutoff_diam_mm: f64,
    pub positive_moth_margin_share: f64,
    pub call_profiles: Vec<CallPreySonarProfile>,
}

/// Computes the Rayleigh-Mie backscattering target strength (dB re 1 at `ref_dist_m`, typically 0.1 m)
/// for an idealized spherical insect prey of radius `prey_radius_m` at frequency `freq_hz`
/// (Houston, Boonman & Jones 2004; Stilz & Schnitzler 2012).
pub fn rayleigh_mie_target_strength_db(
    freq_hz: f64,
    prey_radius_m: f64,
    speed_of_sound_mps: f64,
    ref_dist_m: f64,
) -> f64 {
    let f = freq_hz.max(100.0);
    let a = prey_radius_m.max(1e-5);
    let c = speed_of_sound_mps.max(250.0);
    let r0 = ref_dist_m.max(0.01);
    let ka = 2.0 * std::f64::consts::PI * f * a / c;
    let ka4 = ka.powi(4);
    let sigma_bs = std::f64::consts::PI * a * a * (4.0 * ka4 / (1.0 + 4.0 * ka4));
    let denom = 4.0 * std::f64::consts::PI * r0 * r0;
    10.0 * (sigma_bs / denom).max(1e-30).log10()
}

/// Solves the two-way active bat sonar equation:
/// `EL(r) = SL + TS(f, a) - 40 log10(r / r0) - 2 * alpha(f) * (r - r0) = hearing_threshold_db`
/// for maximum prey detection distance `r` in meters.
pub fn active_sonar_prey_range_m(
    freq_hz: f64,
    prey_radius_m: f64,
    source_level_db: f64,
    hearing_threshold_db: f64,
    atmo: &AtmosphericAcousticConditions,
) -> f64 {
    let c = speed_of_sound_m_per_s(
        atmo.temperature_c,
        atmo.relative_humidity_pct,
        atmo.pressure_kpa,
    );
    let r0 = 0.1_f64;
    let ts_db = rayleigh_mie_target_strength_db(freq_hz, prey_radius_m, c, r0);
    let alpha = iso9613_absorption_db_per_m(
        freq_hz,
        atmo.temperature_c,
        atmo.relative_humidity_pct,
        atmo.pressure_kpa,
    );
    let budget_db = source_level_db + ts_db - hearing_threshold_db;
    if budget_db <= 0.0 {
        return 0.0;
    }

    let two_way_tl = |r: f64| 40.0 * (r / r0).log10() + 2.0 * alpha * (r - r0);
    let mut lo = r0;
    let mut hi = r0 * 2.0;
    while two_way_tl(hi) < budget_db && hi < 200.0 {
        hi *= 2.0;
    }
    hi = hi.min(200.0);
    if two_way_tl(hi) < budget_db {
        return hi;
    }
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if two_way_tl(mid) < budget_db {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

pub fn compute_prey_sonar_audit(
    calls: &[DetectedCallEvent],
    atmo: &AtmosphericAcousticConditions,
) -> PreySonarSummary {
    const HEARING_THRESHOLD_DB: f64 = 20.0;
    const FLIGHT_SPEED_MPS: f64 = 5.0;
    const SMALL_MIDGE_R_M: f64 = 0.002;
    const MEDIUM_MOTH_R_M: f64 = 0.006;
    const LARGE_BEETLE_R_M: f64 = 0.015;

    let c = speed_of_sound_m_per_s(
        atmo.temperature_c,
        atmo.relative_humidity_pct,
        atmo.pressure_kpa,
    );
    let r0 = 0.1_f64;
    let sl_bat = atmo.bat_source_level_db_at_10cm;

    let mut profiles = Vec::with_capacity(calls.len());
    let mut bat_count = 0usize;
    let mut midge_sum = 0.0_f64;
    let mut moth_sum = 0.0_f64;
    let mut beetle_sum = 0.0_f64;
    let mut max_moth = 0.0_f64;
    let mut cutoff_sum = 0.0_f64;
    let mut positive_margin_count = 0usize;

    for call in calls {
        let f_hz = (call.f_peak_khz.max(0.25)) * 1000.0;
        let sl = if call.domain == TaxonDomain::BatChiroptera {
            sl_bat
        } else {
            atmo.bird_source_level_db_at_1m + 20.0
        };
        let lambda_m = c / f_hz;
        let wavelength_mm = lambda_m * 1000.0;
        let rayleigh_cutoff_diam_mm = (lambda_m / std::f64::consts::PI) * 1000.0;
        let alpha = iso9613_absorption_db_per_m(
            f_hz,
            atmo.temperature_c,
            atmo.relative_humidity_pct,
            atmo.pressure_kpa,
        );

        let small_midge_ts_db = rayleigh_mie_target_strength_db(f_hz, SMALL_MIDGE_R_M, c, r0);
        let medium_moth_ts_db = rayleigh_mie_target_strength_db(f_hz, MEDIUM_MOTH_R_M, c, r0);
        let large_beetle_ts_db = rayleigh_mie_target_strength_db(f_hz, LARGE_BEETLE_R_M, c, r0);

        let small_midge_range_m =
            active_sonar_prey_range_m(f_hz, SMALL_MIDGE_R_M, sl, HEARING_THRESHOLD_DB, atmo);
        let medium_moth_range_m =
            active_sonar_prey_range_m(f_hz, MEDIUM_MOTH_R_M, sl, HEARING_THRESHOLD_DB, atmo);
        let large_beetle_range_m =
            active_sonar_prey_range_m(f_hz, LARGE_BEETLE_R_M, sl, HEARING_THRESHOLD_DB, atmo);

        let overlap_distance_m = 0.5 * c * (call.duration_ms.max(0.05) * 0.001);
        let moth_overlap_margin_m = medium_moth_range_m - overlap_distance_m;
        let moth_reaction_time_ms = (medium_moth_range_m / FLIGHT_SPEED_MPS) * 1000.0;

        let ka_moth = 2.0 * std::f64::consts::PI * f_hz * MEDIUM_MOTH_R_M / c;
        let moth_scattering_regime = if ka_moth < 0.5 {
            "Rayleigh-Limited".to_string()
        } else if ka_moth <= 1.5 {
            "Mie-Transition".to_string()
        } else {
            "Geometric-Optimal".to_string()
        };

        if call.domain == TaxonDomain::BatChiroptera {
            bat_count += 1;
            midge_sum += small_midge_range_m;
            moth_sum += medium_moth_range_m;
            beetle_sum += large_beetle_range_m;
            max_moth = max_moth.max(medium_moth_range_m);
            cutoff_sum += rayleigh_cutoff_diam_mm;
            if moth_overlap_margin_m > 0.0 {
                positive_margin_count += 1;
            }
        }

        profiles.push(CallPreySonarProfile {
            call_id: call.id,
            species_code: call.primary_code().to_string(),
            domain: call.domain.label().to_string(),
            peak_freq_khz: call.f_peak_khz,
            wavelength_mm,
            rayleigh_cutoff_diam_mm,
            absorption_db_per_m: alpha,
            small_midge_ts_db,
            medium_moth_ts_db,
            large_beetle_ts_db,
            small_midge_range_m,
            medium_moth_range_m,
            large_beetle_range_m,
            overlap_distance_m,
            moth_overlap_margin_m,
            moth_reaction_time_ms,
            moth_scattering_regime,
        });
    }

    let denom = bat_count.max(1) as f64;
    PreySonarSummary {
        hearing_threshold_db_spl: HEARING_THRESHOLD_DB,
        reference_source_level_db_spl: sl_bat,
        flight_speed_mps: FLIGHT_SPEED_MPS,
        bat_calls_analyzed: bat_count,
        mean_small_midge_range_m: if bat_count > 0 { midge_sum / denom } else { 0.0 },
        mean_medium_moth_range_m: if bat_count > 0 { moth_sum / denom } else { 0.0 },
        mean_large_beetle_range_m: if bat_count > 0 { beetle_sum / denom } else { 0.0 },
        max_medium_moth_range_m: max_moth,
        mean_rayleigh_cutoff_diam_mm: if bat_count > 0 { cutoff_sum / denom } else { 0.0 },
        positive_moth_margin_share: if bat_count > 0 {
            positive_margin_count as f64 / denom
        } else {
            0.0
        },
        call_profiles: profiles,
    }
}

pub fn format_prey_sonar_csv(summary: &PreySonarSummary) -> String {
    let mut out = String::from(
        "call_id,species_code,domain,peak_freq_khz,wavelength_mm,rayleigh_cutoff_diam_mm,absorption_db_per_m,small_midge_ts_db,medium_moth_ts_db,large_beetle_ts_db,small_midge_range_m,medium_moth_range_m,large_beetle_range_m,overlap_distance_m,moth_overlap_margin_m,moth_reaction_time_ms,moth_scattering_regime\r\n",
    );
    for p in &summary.call_profiles {
        out.push_str(&format!(
            "{},{},{},{:.3},{:.3},{:.3},{:.4},{:.2},{:.2},{:.2},{:.3},{:.3},{:.3},{:.3},{:.3},{:.1},{}\r\n",
            p.call_id,
            csv_escape(&p.species_code),
            csv_escape(&p.domain),
            p.peak_freq_khz,
            p.wavelength_mm,
            p.rayleigh_cutoff_diam_mm,
            p.absorption_db_per_m,
            p.small_midge_ts_db,
            p.medium_moth_ts_db,
            p.large_beetle_ts_db,
            p.small_midge_range_m,
            p.medium_moth_range_m,
            p.large_beetle_range_m,
            p.overlap_distance_m,
            p.moth_overlap_margin_m,
            p.moth_reaction_time_ms,
            csv_escape(&p.moth_scattering_regime),
        ));
    }
    out
}

pub fn export_prey_sonar_csv(path: &Path, summary: &PreySonarSummary) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed creating prey sonar CSV directory: {e}"))?;
        }
    }
    fs::write(path, format_prey_sonar_csv(summary))
        .map_err(|e| format!("Write prey sonar CSV failed: {e}"))
}

pub fn build_recording_inspection_report(
    source_name: &str,
    sample_rate_hz: u32,
    duration_s: f64,
    guano: Option<&GuanoMetadata>,
    spec: &Spectrogram,
    calls: &[DetectedCallEvent],
    harmonics: &[HarmonicStackProfile],
    clusters: &RepertoireClusterReport,
    indices: &SoundscapeIndices,
) -> RecordingInspectionReport {
    build_recording_inspection_report_with_conditions(
        source_name,
        sample_rate_hz,
        duration_s,
        guano,
        spec,
        calls,
        harmonics,
        clusters,
        indices,
        &AtmosphericAcousticConditions::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn build_recording_inspection_report_with_conditions(
    source_name: &str,
    sample_rate_hz: u32,
    duration_s: f64,
    guano: Option<&GuanoMetadata>,
    spec: &Spectrogram,
    calls: &[DetectedCallEvent],
    harmonics: &[HarmonicStackProfile],
    clusters: &RepertoireClusterReport,
    indices: &SoundscapeIndices,
    atmo: &AtmosphericAcousticConditions,
) -> RecordingInspectionReport {
    let bouts = analyze_call_bouts(calls, 350.0);
    let band_energy_budget = compute_acoustic_band_budget(spec);
    let guild_biodiversity = compute_guild_biodiversity(calls, harmonics, clusters, duration_s);
    let atmospheric_detection = compute_atmospheric_detection_summary(calls, atmo);
    let echolocation_kinematics = compute_echolocation_kinematics(calls, atmo);
    let niche_partitioning = compute_acoustic_niche_partitioning(calls);
    let prey_sonar = compute_prey_sonar_audit(calls, atmo);
    let bat_calls = calls
        .iter()
        .filter(|c| c.domain == TaxonDomain::BatChiroptera)
        .count();
    let bird_calls = calls
        .iter()
        .filter(|c| c.domain == TaxonDomain::BirdAves)
        .count();
    let feeding_buzz_calls = calls
        .iter()
        .filter(|c| c.phase == BehavioralPhase::TerminalFeedingBuzz)
        .count();
    let ipis: Vec<f64> = calls.iter().filter_map(|c| c.ipi_ms).collect();
    let (mean_ipi_ms, ipi_cv) = mean_and_cv(&ipis);
    let mean_pulse_rate_hz = if duration_s > 1e-6 {
        calls.len() as f64 / duration_s
    } else {
        0.0
    };

    RecordingInspectionReport {
        schema_version: "sonowing_inspection_v1".to_string(),
        source_name: source_name.to_string(),
        sample_rate_hz,
        nyquist_khz: sample_rate_hz as f64 * 0.0005,
        duration_s,
        total_calls: calls.len(),
        bat_calls,
        bird_calls,
        feeding_buzz_calls,
        mean_ipi_ms,
        ipi_cv,
        mean_pulse_rate_hz,
        bouts,
        band_energy_budget,
        guild_biodiversity,
        atmospheric_detection,
        echolocation_kinematics,
        niche_partitioning,
        prey_sonar,
        guano: guano.cloned(),
        soundscape_indices: indices.clone(),
        cluster_report: clusters.clone(),
        harmonic_profiles: harmonics.to_vec(),
        detected_calls: calls.to_vec(),
    }
}

pub fn export_recording_inspection_json(
    path: &Path,
    report: &RecordingInspectionReport,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed creating inspection JSON directory: {e}"))?;
        }
    }
    let json = serde_json::to_string_pretty(report)
        .map_err(|e| format!("Inspection JSON serialize error: {e}"))?;
    fs::write(path, json).map_err(|e| format!("Write inspection JSON failed: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::call_extractor::{extract_calls, DetectorConfig};
    use crate::dsp::{compute_stft, StftConfig};
    use crate::harmonic_tracker::analyze_harmonic_stacks;
    use crate::mfcc_cluster::{analyze_repertoire_clusters, ManifoldClusterConfig};
    use crate::soundscape_indices::compute_soundscape_indices;
    use crate::synth_presets::{synthesize_preset, BuiltinPreset};

    #[test]
    fn workset_canonical_roundtrip_preserves_sha256() {
        let rec = synthesize_preset(BuiltinPreset::B1MyluFeedingBuzz);
        let spec = compute_stft(
            &rec.samples,
            rec.sample_rate_hz,
            StftConfig {
                fft_size: 512,
                hop_size: 64,
                ..Default::default()
            },
        );
        let calls = extract_calls(&rec.samples, &spec, DetectorConfig::default());
        let harmonics = analyze_harmonic_stacks(&calls, &spec);
        let clusters =
            analyze_repertoire_clusters(&calls, &spec, ManifoldClusterConfig::default());
        let indices = compute_soundscape_indices(&rec.samples, &spec);

        let payload = WorksetPayload {
            schema_version: "1.1.0".to_string(),
            source_name: rec.source_name.clone(),
            source_path: None,
            preset_code: Some("B1".to_string()),
            sample_rate_hz: rec.sample_rate_hz,
            duration_s: rec.duration_s(),
            guano: rec.guano.clone(),
            detected_calls: calls,
            harmonic_profiles: harmonics,
            cluster_report: clusters,
            soundscape_indices: indices,
        };
        let env = SignedWorksetEnvelope::build(payload).unwrap();
        let before = SignedWorksetEnvelope::canonical_payload_json(&env.payload).unwrap();
        let ws_path = std::env::temp_dir().join("sonowing_exporters_roundtrip_check.sonoworkset.json");
        let _ = std::fs::remove_file(&ws_path);
        env.save_to_file(&ws_path).unwrap();
        let loaded = SignedWorksetEnvelope::load_verified(&ws_path).unwrap();
        let after = SignedWorksetEnvelope::canonical_payload_json(&loaded.payload).unwrap();
        let _ = std::fs::remove_file(&ws_path);
        assert_eq!(before, after);
    }

    #[test]
    fn csv_escape_handles_rfc4180_commas_quotes_and_newlines() {
        assert_eq!(csv_escape("MYLU_Demo.wav"), "MYLU_Demo.wav");
        assert_eq!(csv_escape("site_A, plot_2.wav"), "\"site_A, plot_2.wav\"");
        assert_eq!(csv_escape("call_\"buzz\".wav"), "\"call_\"\"buzz\"\".wav\"");
        assert_eq!(csv_escape("line1\nline2"), "\"line1\nline2\"");
    }

    #[test]
    fn batch_classifier_diagnostic_evaluates_all_nine_presets_across_snr_thresholds() {
        let rep = evaluate_batch_classifier_diagnostic(&[10.0, 14.0]);
        assert_eq!(rep.schema_version, "sonowing_classifier_diagnostic_v1");
        assert_eq!(rep.preset_count, 9);
        assert_eq!(rep.snr_thresholds_db, vec![10.0, 14.0]);
        assert_eq!(rep.rows.len(), 18);
        assert!(rep.total_calls_evaluated > 0);
        assert!(rep.overall_precision > 0.5 && rep.overall_precision <= 1.0);
        assert!(!rep.confusion_matrix.is_empty());
    }

    #[test]
    fn batch_classifier_diagnostic_json_and_csv_export_roundtrip_are_valid() {
        let out_dir = std::env::temp_dir().join(format!(
            "sonowing_diag_export_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&out_dir);
        let (jp, cp, rep) = export_classifier_diagnostic_files(&out_dir, &[12.0])
            .expect("classifier diagnostic export succeeds");
        assert!(jp.exists());
        assert!(cp.exists());

        let parsed: BatchClassifierDiagnosticReport =
            serde_json::from_str(&std::fs::read_to_string(&jp).expect("read diag json"))
                .expect("parse diag json");
        assert_eq!(parsed.rows.len(), rep.rows.len());

        let csv_txt = std::fs::read_to_string(&cp).expect("read diag csv");
        let lines: Vec<&str> = csv_txt.lines().collect();
        assert!(lines.len() >= 11, "header + 9 preset rows + confusion cells");
        assert!(lines[0].starts_with("record_type,snr_threshold_db,preset_or_expected"));
        assert!(lines.iter().any(|l| l.starts_with("PRESET_SNR,")));
        assert!(lines.iter().any(|l| l.starts_with("CONFUSION_CELL,")));

        let _ = std::fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn batch_classifier_higher_snr_threshold_never_increases_detected_calls() {
        let low_snr = evaluate_batch_classifier_diagnostic(&[8.0]);
        let high_snr = evaluate_batch_classifier_diagnostic(&[22.0]);
        assert!(
            high_snr.total_calls_evaluated <= low_snr.total_calls_evaluated,
            "22 dB calls ({}) should be <= 8 dB calls ({})",
            high_snr.total_calls_evaluated,
            low_snr.total_calls_evaluated
        );
    }

    #[test]
    fn bout_rhythm_and_inspection_json_capture_feeding_buzz_and_band_shares() {
        let rec = synthesize_preset(BuiltinPreset::B1MyluFeedingBuzz);
        let spec = compute_stft(
            &rec.samples,
            rec.sample_rate_hz,
            StftConfig {
                fft_size: 512,
                hop_size: 64,
                ..Default::default()
            },
        );
        let calls = extract_calls(&rec.samples, &spec, DetectorConfig::default());
        let harmonics = analyze_harmonic_stacks(&calls, &spec);
        let clusters =
            analyze_repertoire_clusters(&calls, &spec, ManifoldClusterConfig::default());
        let indices = compute_soundscape_indices(&rec.samples, &spec);

        let report = build_recording_inspection_report(
            &rec.source_name,
            rec.sample_rate_hz,
            rec.duration_s(),
            rec.guano.as_ref(),
            &spec,
            &calls,
            &harmonics,
            &clusters,
            &indices,
        );
        assert_eq!(report.schema_version, "sonowing_inspection_v1");
        assert!(report.total_calls > 0);
        assert_eq!(report.bat_calls + report.bird_calls, report.total_calls);
        assert!(!report.bouts.is_empty());
        assert!(
            report.band_energy_budget.low_bat_16_to_60khz_share
                + report.band_energy_budget.high_bat_gt_60khz_share
                > 0.5
        );

        let out_path = std::env::temp_dir().join(format!(
            "sonowing_inspection_test_{}.json",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&out_path);
        export_recording_inspection_json(&out_path, &report).expect("export inspection json");
        let parsed: RecordingInspectionReport =
            serde_json::from_str(&std::fs::read_to_string(&out_path).expect("read json"))
                .expect("parse inspection json");
        assert_eq!(parsed.total_calls, report.total_calls);
        assert_eq!(parsed.bouts.len(), report.bouts.len());
        assert!(parsed.guild_biodiversity.total_species_richness >= 1);
        assert!(parsed.guild_biodiversity.calls_per_minute > 0.0);
        let _ = std::fs::remove_file(&out_path);
    }

    #[test]
    fn guild_biodiversity_computes_shannon_pielou_and_overtone_share() {
        let rec = synthesize_preset(BuiltinPreset::M1RiparianBatAndBirdDual);
        let spec = compute_stft(
            &rec.samples,
            rec.sample_rate_hz,
            StftConfig {
                fft_size: 512,
                hop_size: 64,
                ..Default::default()
            },
        );
        let calls = extract_calls(&rec.samples, &spec, DetectorConfig::default());
        let harmonics = analyze_harmonic_stacks(&calls, &spec);
        let clusters =
            analyze_repertoire_clusters(&calls, &spec, ManifoldClusterConfig::default());
        let guild = compute_guild_biodiversity(&calls, &harmonics, &clusters, rec.duration_s());
        assert!(guild.total_species_richness >= 2);
        assert!(guild.shannon_diversity_h > 0.0);
        assert!(guild.pielou_evenness_j > 0.0 && guild.pielou_evenness_j <= 1.0);
        assert!(guild.overtone_dominant_share >= 0.0 && guild.overtone_dominant_share <= 1.0);
    }

    #[test]
    fn iso9613_absorption_and_active_space_range_are_physically_consistent() {
        let cond = AtmosphericAcousticConditions::default();
        let a4 = iso9613_absorption_db_per_m(4_000.0, cond.temperature_c, cond.relative_humidity_pct, cond.pressure_kpa);
        let a20 = iso9613_absorption_db_per_m(20_000.0, cond.temperature_c, cond.relative_humidity_pct, cond.pressure_kpa);
        let a40 = iso9613_absorption_db_per_m(40_000.0, cond.temperature_c, cond.relative_humidity_pct, cond.pressure_kpa);
        let a80 = iso9613_absorption_db_per_m(80_000.0, cond.temperature_c, cond.relative_humidity_pct, cond.pressure_kpa);

        assert!(a4 < a20 && a20 < a40 && a40 < a80);
        // ISO 9613-1 @ 20 C, 60% RH, 101.325 kPa: ~1.30 dB/m at 40 kHz
        assert!(a40 > 1.0 && a40 < 1.8, "unexpected 40 kHz alpha: {a40}");

        let r40 = effective_detection_range_m(40_000.0, 110.0, 0.1, 25.0, 12.0, &cond);
        let r80 = effective_detection_range_m(80_000.0, 110.0, 0.1, 25.0, 12.0, &cond);
        assert!(r40 > r80 && r80 > 2.0);
        let tl_check = 20.0 * (r40 / 0.1).log10() + a40 * (r40 - 0.1);
        assert!((tl_check - (110.0 - 25.0 - 12.0)).abs() < 1e-3);

        let rec = synthesize_preset(BuiltinPreset::M1RiparianBatAndBirdDual);
        let spec = compute_stft(
            &rec.samples,
            rec.sample_rate_hz,
            StftConfig {
                fft_size: 512,
                hop_size: 64,
                ..Default::default()
            },
        );
        let calls = extract_calls(&rec.samples, &spec, DetectorConfig::default());
        let summary = compute_atmospheric_detection_summary(&calls, &cond);
        assert_eq!(summary.call_profiles.len(), calls.len());
        assert!(summary.mean_detection_range_m > 0.0);
        let csv = format_atmospheric_detection_csv(&summary);
        assert!(csv.contains("absorption_db_per_m,attenuation_10m_db,max_detection_range_m"));
        assert!(csv.lines().count() >= 2);
    }

    #[test]
    fn echolocation_kinematics_computes_overlap_window_doppler_and_clutter_guilds() {
        let c0 = speed_of_sound_m_per_s(0.0, 0.0, 101.325);
        let c20 = speed_of_sound_m_per_s(20.0, 60.0, 101.325);
        assert!((c0 - 331.3).abs() < 0.2);
        assert!(c20 > 343.0 && c20 < 345.0);

        let rec = synthesize_preset(BuiltinPreset::B1MyluFeedingBuzz);
        let spec = compute_stft(
            &rec.samples,
            rec.sample_rate_hz,
            StftConfig {
                fft_size: 512,
                hop_size: 64,
                ..Default::default()
            },
        );
        let calls = extract_calls(&rec.samples, &spec, DetectorConfig::default());
        let cond = AtmosphericAcousticConditions::default();
        let kin = compute_echolocation_kinematics(&calls, &cond);
        assert_eq!(kin.call_profiles.len(), calls.len());
        assert!(kin.bat_calls_analyzed > 0);
        assert!(kin.mean_overlap_distance_m > 0.05 && kin.mean_overlap_distance_m < 5.0);
        assert!(kin.mean_doppler_sensitivity_khz_per_mps > 0.10);
        if let Some(p) = kin.call_profiles.first() {
            let expected_ov = 0.5 * kin.speed_of_sound_m_per_s * (p.duration_ms * 0.001);
            assert!((p.overlap_distance_m - expected_ov).abs() < 1e-6);
        }
        let csv = format_echolocation_kinematics_csv(&kin);
        assert!(csv.contains("overlap_distance_m,max_unambiguous_range_m,overlap_free_window_m"));
        assert!(csv.lines().count() >= 2);
    }

    #[test]
    fn acoustic_niche_partitioning_computes_pianka_overlap_tbp_and_csv() {
        assert!((pianka_niche_overlap(&[0.5, 0.5, 0.0], &[0.5, 0.5, 0.0]) - 1.0).abs() < 1e-12);
        assert!(pianka_niche_overlap(&[1.0, 0.0, 0.0], &[0.0, 0.0, 1.0]).abs() < 1e-12);

        let rec = synthesize_preset(BuiltinPreset::M1RiparianBatAndBirdDual);
        let spec = compute_stft(
            &rec.samples,
            rec.sample_rate_hz,
            StftConfig {
                fft_size: 512,
                hop_size: 64,
                ..Default::default()
            },
        );
        let calls = extract_calls(&rec.samples, &spec, DetectorConfig::default());
        let niche = compute_acoustic_niche_partitioning(&calls);
        assert!(niche.taxon_count >= 2);
        assert!(niche.pair_count >= 1);
        assert!(niche.mean_time_bandwidth_product > 0.0795);
        assert!((0.0..=1.0).contains(&niche.mean_pianka_overlap));
        assert!(
            (niche.spectral_partitioning_index - (1.0 - niche.mean_pianka_overlap)).abs() < 1e-12
        );
        // Riparian bat (ultrasonic) and bird (audible) must have at least one cleanly partitioned pair
        assert!(
            niche
                .pairwise_overlaps
                .iter()
                .any(|p| p.pianka_overlap_o_jk < 0.15 && p.partition_regime == "Partitioned"),
            "Expected ultrasonic bat vs audible bird pair to be spectrally partitioned: {:?}",
            niche.pairwise_overlaps
        );

        let csv = format_acoustic_niche_csv(&niche);
        assert!(csv.contains("SUMMARY,COMMUNITY,ALL"));
        assert!(csv.contains("TAXON,"));
        assert!(csv.contains("PAIR,"));
    }

    #[test]
    fn prey_sonar_rayleigh_mie_scaling_and_two_way_equation_are_exact() {
        let cond = AtmosphericAcousticConditions::default();
        let c = speed_of_sound_m_per_s(
            cond.temperature_c,
            cond.relative_humidity_pct,
            cond.pressure_kpa,
        );
        // Deep Rayleigh regime (ka << 1): doubling frequency raises TS by ~12.04 dB (f^4 scaling)
        let ts_2k = rayleigh_mie_target_strength_db(2_000.0, 0.001, c, 0.1);
        let ts_4k = rayleigh_mie_target_strength_db(4_000.0, 0.001, c, 0.1);
        assert!(
            ((ts_4k - ts_2k) - 12.0412).abs() < 0.05,
            "Rayleigh f^4 scaling expected +12.04 dB, got {}",
            ts_4k - ts_2k
        );

        // Geometric limit (ka >> 1): TS approaches 10*log10(a^2 / (4*r0^2))
        let ts_geom = rayleigh_mie_target_strength_db(200_000.0, 0.020, c, 0.1);
        let expected_geom = 10.0 * ((0.020_f64 * 0.020) / (4.0 * 0.1 * 0.1)).log10();
        assert!((ts_geom - expected_geom).abs() < 0.01);

        // Two-way active sonar equation exact residual check at 40 kHz for 6 mm moth
        let f_hz = 40_000.0;
        let r_moth = active_sonar_prey_range_m(f_hz, 0.006, 110.0, 20.0, &cond);
        let r_midge = active_sonar_prey_range_m(f_hz, 0.002, 110.0, 20.0, &cond);
        let r_beetle = active_sonar_prey_range_m(f_hz, 0.015, 110.0, 20.0, &cond);
        assert!(r_midge > 0.2 && r_midge < r_moth && r_moth < r_beetle);

        let ts_moth = rayleigh_mie_target_strength_db(f_hz, 0.006, c, 0.1);
        let alpha = iso9613_absorption_db_per_m(
            f_hz,
            cond.temperature_c,
            cond.relative_humidity_pct,
            cond.pressure_kpa,
        );
        let el_at_r =
            110.0 + ts_moth - 40.0 * (r_moth / 0.1).log10() - 2.0 * alpha * (r_moth - 0.1);
        assert!(
            (el_at_r - 20.0).abs() < 1e-3,
            "Two-way sonar equation residual failed: EL={el_at_r}"
        );

        // Full recording audit + CSV formatting
        let rec = synthesize_preset(BuiltinPreset::B1MyluFeedingBuzz);
        let spec = compute_stft(
            &rec.samples,
            rec.sample_rate_hz,
            StftConfig {
                fft_size: 512,
                hop_size: 64,
                ..Default::default()
            },
        );
        let calls = extract_calls(&rec.samples, &spec, DetectorConfig::default());
        let sonar = compute_prey_sonar_audit(&calls, &cond);
        assert!(sonar.bat_calls_analyzed > 0);
        assert!(sonar.mean_small_midge_range_m < sonar.mean_medium_moth_range_m);
        assert!(sonar.mean_medium_moth_range_m < sonar.mean_large_beetle_range_m);
        assert!((0.0..=1.0).contains(&sonar.positive_moth_margin_share));
        let csv = format_prey_sonar_csv(&sonar);
        assert!(csv.contains("rayleigh_cutoff_diam_mm,absorption_db_per_m,small_midge_ts_db"));
        assert!(csv.lines().count() >= 2);
    }
}
