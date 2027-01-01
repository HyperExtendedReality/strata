//! View edges: the corners of the view are worked out in double precision
//! (`STRATA_FIX_VIEW_EDGES`).
//!
//! The engine turns a point of the screen into its near and its far point in
//! the world: it multiplies the view's three matrices and inverts the product,
//! all in single precision. With the camera's near plane at 0.05 or 0.15 and
//! the far one at 10,000 the far point lands some hundred units aside, a
//! different way at each step of the camera. The planes through the eye and
//! those points are the sides of the view that some objects are held against,
//! so one near the edge of the screen can go missing for a frame.
//!
//! [`corner`] does the whole of that function's work, from the same matrices.
//!
//! GPL-3.0-or-later.

/// The view's matrices, rows of a row vector's product: world to camera,
/// camera to clip space, clip space to pixels.
const MATRICES: [usize; 3] = [0x40, 0x80, 0x200];

type Matrix = [[f64; 4]; 4];

fn product(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|row| {
        std::array::from_fn(|column| (0..4).map(|k| a[row][k] * b[k][column]).sum())
    })
}

/// The inverse but for its scale, which a point's division by `w` takes out.
fn adjugate(m: &Matrix) -> Matrix {
    let minor = |a: usize, b: usize, c: usize, d: usize| m[a][c] * m[b][d] - m[b][c] * m[a][d];
    let upper = [
        minor(0, 1, 0, 1),
        minor(0, 1, 0, 2),
        minor(0, 1, 0, 3),
        minor(0, 1, 1, 2),
        minor(0, 1, 1, 3),
        minor(0, 1, 2, 3),
    ];
    let lower = [
        minor(2, 3, 0, 1),
        minor(2, 3, 0, 2),
        minor(2, 3, 0, 3),
        minor(2, 3, 1, 2),
        minor(2, 3, 1, 3),
        minor(2, 3, 2, 3),
    ];
    // Three elements of row `r` of `m` against a pair of rows' minors.
    let first = |r: usize, s: &[f64; 6]| m[r][1] * s[5] - m[r][2] * s[4] + m[r][3] * s[3];
    let second = |r: usize, s: &[f64; 6]| m[r][0] * s[5] - m[r][2] * s[2] + m[r][3] * s[1];
    let third = |r: usize, s: &[f64; 6]| m[r][0] * s[4] - m[r][1] * s[2] + m[r][3] * s[0];
    let fourth = |r: usize, s: &[f64; 6]| m[r][0] * s[3] - m[r][1] * s[1] + m[r][2] * s[0];
    [
        [
            first(1, &lower),
            -first(0, &lower),
            first(3, &upper),
            -first(2, &upper),
        ],
        [
            -second(1, &lower),
            second(0, &lower),
            -second(3, &upper),
            second(2, &upper),
        ],
        [
            third(1, &lower),
            -third(0, &lower),
            third(3, &upper),
            -third(2, &upper),
        ],
        [
            -fourth(1, &lower),
            fourth(0, &lower),
            -fourth(3, &upper),
            fourth(2, &upper),
        ],
    ]
}

/// The world's points at depth 0 and 1 under the pixel `x`, `y`. A view
/// without an inverse gives no number, as the title's own does; whoever asks
/// tests for that.
pub(super) fn points(matrices: [[[f32; 4]; 4]; 3], x: f32, y: f32) -> [[f32; 4]; 2] {
    let [camera, lens, screen] = matrices.map(|m| m.map(|row| row.map(f64::from)));
    let back = adjugate(&product(&product(&camera, &lens), &screen));
    [0.0, 1.0].map(|depth| {
        let at: [f64; 4] = std::array::from_fn(|k| {
            f64::from(x) * back[0][k] + f64::from(y) * back[1][k] + depth * back[2][k] + back[3][k]
        });
        [
            (at[0] / at[3]) as f32,
            (at[1] / at[3]) as f32,
            (at[2] / at[3]) as f32,
            1.0,
        ]
    })
}

/// # Safety
/// The title's own call: `view` is a view, `near` and `far` take a point each.
pub(super) unsafe extern "system" fn corner(
    view: *const u8,
    x: f32,
    y: f32,
    near: *mut [f32; 4],
    far: *mut [f32; 4],
) {
    // SAFETY: by this function's contract; the three matrices lie in the view.
    unsafe {
        let [at_near, at_far] = points(
            MATRICES.map(|at| view.add(at).cast::<[[f32; 4]; 4]>().read()),
            x,
            y,
        );
        near.write(at_near);
        far.write(at_far);
    }
}
