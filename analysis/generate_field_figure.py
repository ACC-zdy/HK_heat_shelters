"""Archive verified field audit records (30 Nov 2026) and generate two
six-panel photographic evidence plates matching Paper Palatino typography:
- fig6_field_audit: Operational access, maintenance outages, and signage
- fig7_field_amenities: Accessible ramps/lifts, rest seating, shade, and lighting
Zero em-dashes, zero text overlap, clean 1.72:1 horizontal panels.
"""
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageFilter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

V2 = Path(__file__).resolve().parent.parent
RAW = Path(__file__).resolve().parent.parent / 'field_audit' / 'raw_photos'
FA = V2 / 'field_audit'
SEL = FA / 'selected_photos'
FIG = V2 / 'figures'
SEL.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

NAVY = '#1B365D'
TERRA = '#C84B31'
TEAL = '#2A8C82'
AMBER = '#D9822B'
SLATE = '#3A7CA5'
PLUM = '#6C4F7B'
INK = '#1E293B'

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Palatino Linotype', 'Palatino', 'DejaVu Serif'],
    'font.size': 8.5,
    'text.color': INK,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.facecolor': 'white',
    'figure.facecolor': 'white',
})

# 1. Machine-readable verified field audit log CSV (EXIF date 2026-11-30)
rows = [
    {
        'corridor_id': 'S1', 'corridor_name': 'Un Chau -> Lai Kok CH', 'hall_id': 'H072',
        'hall_status': 'Candidate (Consensus #1)', 'date_exif': '2026-11-30', 'arrival_time': '17:22',
        'model_dist_m': 456, 'model_climb_m': 0.6, 'model_08_min': 9.6, 'model_12_min': 6.4,
        'field_time_str': '07:48', 'field_sec': 468, 'field_floor': 'G/F',
        'field_step_free': 'Flat + G/F ramp', 'forced_stairs': '0',
        'posted_hours_onsite': 'None (all outdoor street links)',
        'consumer_map_hours': 'N/A (24h street)', 'heat_signage': 'No (candidate)',
        'shade_pct': 40, 'benches': 'Yes', 'lighting': 'Good',
    },
    {
        'corridor_id': 'S2', 'corridor_name': 'WTS CC -> Chuk Yuen CC', 'hall_id': 'H013->H010',
        'hall_status': 'Day-only (H013) -> Candidate (H010)', 'date_exif': '2026-11-30', 'arrival_time': '15:37',
        'model_dist_m': 958, 'model_climb_m': 32.5, 'model_08_min': 23.6, 'model_12_min': 15.7,
        'field_time_str': '18:10', 'field_sec': 1090, 'field_floor': 'H013 G/F; H010 G/F',
        'field_step_free': 'H013 ramp; H010 ramp+lift', 'forced_stairs': '53 outdoor / 0 via Temple Mall lift',
        'posted_hours_onsite': 'Mall hours unposted (H010 hall 08:00-22:00 Mon-Sat)',
        'consumer_map_hours': 'Temple Mall 06:30-23:30 (Amap)', 'heat_signage': 'H013 Yes (22:00 close); H010 No',
        'shade_pct': 50, 'benches': 'Yes', 'lighting': 'Good',
    },
    {
        'corridor_id': 'S3', 'corridor_name': 'An Tin St -> Lam Tin (East) CH', 'hall_id': 'H067',
        'hall_status': 'Overnight Active Shelter', 'date_exif': '2026-11-30', 'arrival_time': '14:25',
        'model_dist_m': 832, 'model_climb_m': 45.0, 'model_08_min': 21.6, 'model_12_min': 14.4,
        'field_time_str': '21:46', 'field_sec': 1306, 'field_floor': '2/F',
        'field_step_free': 'Lift working; E1 mall escalator under repair', 'forced_stairs': '93',
        'posted_hours_onsite': 'Mall hours unposted (escalator repair sign only)',
        'consumer_map_hours': 'Tak Tin Plaza 06:00-23:30 (Amap); Kai Tin 07:00-20:00 noted',
        'heat_signage': 'Unrecorded on-site',
        'shade_pct': 80, 'benches': 'Yes', 'lighting': 'Good',
    },
    {
        'corridor_id': 'S4', 'corridor_name': 'Centre St Mkt -> Sai Ying Pun CC', 'hall_id': 'H099',
        'hall_status': 'Overnight Active Shelter', 'date_exif': '2026-11-30', 'arrival_time': '18:19',
        'model_dist_m': 380, 'model_climb_m': 31.4, 'model_08_min': 10.1, 'model_12_min': 6.7,
        'field_time_str': '05:17 (esc. assist)', 'field_sec': 317, 'field_floor': 'Unlocated on walk',
        'field_step_free': 'Unverified at door (steep escalator route)', 'forced_stairs': 'Unrecorded',
        'posted_hours_onsite': 'Centre St Escalator 06:00-00:15 (metal plaque)',
        'consumer_map_hours': 'Matched plaque (06:00-00:15)', 'heat_signage': 'Entrance unlocated',
        'shade_pct': 40, 'benches': 'Few/None', 'lighting': 'Escalator lit',
    },
]
pd.DataFrame(rows).to_csv(FA / 'field_audit_verified_20261130.csv', index=False, encoding='utf-8-sig')


def blur_regions(im, boxes):
    if not boxes:
        return im
    w, h = im.size
    out = im.copy()
    for (x0, y0, x1, y1) in boxes:
        px = (int(w * x0), int(h * y0), int(w * x1), int(h * y1))
        patch = out.crop(px).filter(ImageFilter.GaussianBlur(radius=14))
        out.paste(patch, px)
    return out


def crop_aspect(im, box, target_aspect=1.72):
    w, h = im.size
    l, t, r, b = box
    crop = im.crop((int(w * l), int(h * t), int(w * r), int(h * b)))
    cw, ch = crop.size
    cur = cw / ch
    if cur > target_aspect:
        new_w = int(ch * target_aspect)
        dx = (cw - new_w) // 2
        crop = crop.crop((dx, 0, dx + new_w, ch))
    elif cur < target_aspect:
        new_h = int(cw / target_aspect)
        dy = (ch - new_h) // 2
        crop = crop.crop((0, dy, cw, dy + new_h))
    return crop


def build_plate(panels, out_stem):
    fig, axes = plt.subplots(2, 3, figsize=(7.05, 3.88), dpi=300)
    fig.subplots_adjust(left=0.015, right=0.985, top=0.91, bottom=0.02, wspace=0.10, hspace=0.29)

    for ax, (src, out_name, badge, col, title, sub, box, priv_boxes) in zip(axes.flat, panels):
        shutil.copy2(src, SEL / out_name)
        im = ImageOps.exif_transpose(Image.open(src)).convert('RGB')
        im = blur_regions(im, priv_boxes)
        cropped = crop_aspect(im, box, target_aspect=1.72)
        cropped.thumbnail((1400, 900), Image.Resampling.LANCZOS)
        ax.imshow(np.asarray(cropped), aspect='auto')
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color('#CBD5E1')
            sp.set_linewidth(0.8)
        ax.text(0.0, 1.135, f'({badge})  {title}', transform=ax.transAxes,
                fontsize=7.6, fontweight='bold', color=col, ha='left', va='bottom')
        ax.text(0.0, 1.032, sub, transform=ax.transAxes,
                fontsize=6.55, color=INK, ha='left', va='bottom')

    fig.savefig(FIG / f'{out_stem}.pdf', bbox_inches='tight', pad_inches=0.04)
    fig.savefig(FIG / f'{out_stem}.png', dpi=300, bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)
    print(f'Saved {out_stem}.pdf & .png cleanly!')


panels_fig6 = [
    (RAW / '丽阁' / 'IMG_20261130_173436.jpg', 'panel_a_laikok_h072.jpg', 'a', TEAL,
     'Lai Kok CH (H072, Sham Shui Po)', 'G/F flat entry, 0 steps, 7:48 walk; no heat sign',
     (0.02, 0.00, 0.96, 1.00), []),
    (RAW / '黄大仙' / 'IMG_20261130_153539.jpg', 'panel_b_wts_h013_sign.jpg', 'b', NAVY,
     'Wong Tai Sin CC (H013, closes 22:00)', 'Active daytime shelter notice found on-site',
     (0.03, 0.00, 0.90, 0.96), []),
    (RAW / '黄大仙' / 'IMG_20261130_160429.jpg', 'panel_c_temple_mall_bypass.jpg', 'c', SLATE,
     'Temple Mall Lift Bypass (H013-H010)', 'Cuts 53 outdoor steps to 0; closes 23:30 (map)',
     (0.04, 0.02, 0.98, 0.98), []),
    (RAW / '蓝田' / 'IMG_20261130_144031.jpg', 'panel_d_lamtin_stairs.jpg', 'd', TERRA,
     'Lam Tin Hillside Steps (H067 route)', '+45.0 m climb, 93 steps, 21:46 walk (>15 min)',
     (0.04, 0.05, 0.98, 0.98), []),
    (RAW / '蓝田' / 'IMG_20261130_145153.jpg', 'panel_e_taktin_repair.jpg', 'e', AMBER,
     'Tak Tin E1 Escalator Under Repair', 'Active maintenance detour blocks vertical link',
     (0.04, 0.20, 0.96, 0.69), []),
    (RAW / '西营盘正街' / 'IMG_20261130_182544.jpg', 'panel_f_centrest_hours.jpg', 'f', PLUM,
     'Centre St Escalator Plaque (H099 route)', 'Only posted schedule (06:00-00:15); door missed',
     (0.10, 0.04, 0.76, 0.92), []),
]

panels_fig7 = [
    (RAW / '丽阁' / 'IMG_20261130_173238.jpg', 'panel_7a_laikok_ramp.jpg', 'a', TEAL,
     'Lai Kok CH (H072) Entrance Ramp', 'Gentle dual-rail concrete ramp beside steps',
     (0.00, 0.00, 0.77, 1.00), []),
    (RAW / '黄大仙' / 'IMG_20261130_152730.jpg', 'panel_7b_wts_ramp.jpg', 'b', NAVY,
     'Wong Tai Sin CC (H013) Covered Ramp', 'Access ramp & tactile paving to entrance',
     (0.04, 0.02, 0.94, 0.98), []),
    (RAW / '黄大仙' / 'IMG_20261130_155335.jpg', 'panel_7c_chukyuen_lift.jpg', 'c', SLATE,
     'Chuk Yuen CC (H010) Working Lift', 'Interior elevator beside hall stairs',
     (0.06, 0.00, 0.92, 0.98), []),
    (RAW / '丽阁' / 'IMG_20261130_172428.jpg', 'panel_7d_laikok_lighting.jpg', 'd', AMBER,
     'Lai Kok Dusk Lighting & Canopy (17:24)', 'Warm corridor lamps, covered path, rest seats',
     (0.05, 0.02, 0.99, 0.98), [(0.86, 0.68, 0.98, 0.88)]),
    (RAW / '蓝田' / 'IMG_20261130_145041.jpg', 'panel_7e_lamtin_benches.jpg', 'e', '#2E6F40',
     'Lam Tin Shaded Benches & Gazebo (14:50)', 'Pavilions and seating mid-climb (80% shade)',
     (0.04, 0.05, 0.96, 0.96), [(0.60, 0.50, 0.67, 0.68)]),
    (RAW / '西营盘正街' / 'IMG_20261130_182627.jpg', 'panel_7f_centrest_night_stairs.jpg', 'f', PLUM,
     'Centre St Evening Steps (18:26)', 'Overhead escalator lights; no rest benches (40%)',
     (0.02, 0.44, 0.98, 0.91), []),
]

build_plate(panels_fig6, 'fig6_field_audit')
build_plate(panels_fig7, 'fig7_field_amenities')
