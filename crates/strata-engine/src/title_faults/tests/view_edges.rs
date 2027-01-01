//! The corners of the view, against the view they come from.

use super::super::view_edges::{corner, points};

type Matrix = [[f64; 4]; 4];
const PIXELS: [f64; 2] = [2560.0, 1440.0];
const FAR: f64 = 10_000.0;

fn product(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|row| {
        std::array::from_fn(|column| (0..4).map(|k| a[row][k] * b[k][column]).sum())
    })
}

/// A view as the title makes it: at `eye`, turned by `yaw` and `pitch`, `near` its near plane.
fn view(eye: [f64; 3], yaw: f64, pitch: f64, near: f64) -> [Matrix; 3] {
    let (sy, cy, sp, cp) = (yaw.sin(), yaw.cos(), pitch.sin(), pitch.cos());
    // Right, up, back.
    let axes = [
        [cy, sy, 0.0],
        [sy * sp, -cy * sp, cp],
        [sy * cp, -cy * cp, -sp],
    ];
    let mut camera = [[0.0; 4]; 4];
    camera[3][3] = 1.0;
    for (k, axis) in axes.iter().enumerate() {
        for row in 0..3 {
            camera[row][k] = axis[row];
        }
        camera[3][k] = -(0..3).map(|row| axis[row] * eye[row]).sum::<f64>();
    }
    let depth = FAR / (near - FAR);
    let lens = [
        [1.25, 0.0, 0.0, 0.0],
        [0.0, 1.25 * 16.0 / 9.0, 0.0, 0.0],
        [0.0, 0.0, depth, -1.0],
        [0.0, 0.0, near * depth, 0.0],
    ];
    let [w, h] = PIXELS.map(|side| side / 2.0);
    [
        camera,
        lens,
        [
            [w, 0.0, 0.0, 0.0],
            [0.0, -h, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [w, h, 0.0, 1.0],
        ],
    ]
}

/// The pixel a point of the world falls on, by the exact matrices.
fn pixel(view: &[Matrix; 3], point: [f32; 4]) -> [f64; 2] {
    let all = product(&product(&view[0], &view[1]), &view[2]);
    let at: [f64; 4] =
        std::array::from_fn(|k| (0..4).map(|row| f64::from(point[row]) * all[row][k]).sum());
    [at[0] / at[3], at[1] / at[3]]
}

fn stored(view: &[Matrix; 3]) -> [[[f32; 4]; 4]; 3] {
    view.map(|m| m.map(|row| row.map(|v| v as f32)))
}

#[test]
fn the_far_corners_lie_under_the_corners_of_the_screen() {
    for near in [0.05, 0.15] {
        for step in 0..400 {
            let turn = f64::from(step);
            let eye = [
                6000.0 * (turn * 0.7).sin(),
                6000.0 * (turn * 1.3).cos(),
                2.0 + turn % 150.0,
            ];
            let view = view(eye, turn * 0.37, 0.4 * (turn * 0.9).sin(), near);
            for corner in [[0.0, 0.0], [PIXELS[0], 0.0], PIXELS, [0.0, PIXELS[1]]] {
                let [_, far] = points(stored(&view), corner[0] as f32, corner[1] as f32);
                let at = pixel(&view, far);
                let off = (at[0] - corner[0]).hypot(at[1] - corner[1]);
                assert!(off < 0.05, "near {near}, step {step}: {off} pixels off");
            }
        }
    }
}

#[test]
fn the_near_point_is_at_the_near_plane_before_the_eye() {
    let eye = [12.0, -7.0, 3.0];
    let view = view(eye, 0.6, -0.2, 0.15);
    let [near, far] = points(stored(&view), 1280.0, 720.0);
    let away = |point: [f32; 4]| {
        (0..3)
            .map(|k| (f64::from(point[k]) - eye[k]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    assert!((away(near) - 0.15).abs() < 1e-4, "{}", away(near));
    assert!((away(far) / FAR - 1.0).abs() < 0.01, "{}", away(far));
    assert_eq!((near[3], far[3]), (1.0, 1.0));
}

#[test]
fn the_hook_reads_the_three_matrices_where_the_view_has_them() {
    #[repr(C, align(16))]
    struct View([f32; 0x240 / 4]);
    let matrices = stored(&view([1500.0, -2500.0, 40.0], 2.1, 0.1, 0.05));
    let mut title = View([f32::NAN; 0x240 / 4]);
    for (at, matrix) in [0x40, 0x80, 0x200].into_iter().zip(&matrices) {
        title.0[at / 4..at / 4 + 16].copy_from_slice(matrix.as_flattened());
    }
    let (mut near, mut far) = ([0.0; 4], [0.0; 4]);
    // SAFETY: a view of our own and two points.
    unsafe { corner(title.0.as_ptr().cast(), 2560.0, 0.0, &mut near, &mut far) };
    assert_eq!([near, far], points(matrices, 2560.0, 0.0));
    assert!(near.iter().chain(&far).all(|v| v.is_finite()));
}

#[test]
fn a_view_without_an_inverse_gives_no_number() {
    let [near, far] = points([[[0.0; 4]; 4]; 3], 0.0, 0.0);
    assert!(near[..3].iter().chain(&far[..3]).all(|v| !v.is_finite()));
}
