# Generate the HyperdimensionalComputing.jl logo (light and dark variants).
#
# The logo is a 4-dimensional hypercube projected onto the plane (the regular
# octagonal Coxeter B₄ Petrie zonogon), tiled into 6 faces in the four Julia
# colors. Its 16 vertices are all 4-bit binary hypervectors.
#
# Run with:  julia --project=docs docs/logo.jl
# (or plain `julia docs/logo.jl` if CairoMakie is in your global environment)

using CairoMakie

# Julia brand colors (light and dark theme palettes)
const PALETTE_LIGHT = (
    purple = colorant"#9558B2",
    green = colorant"#389826",
    blue = colorant"#4063D8",
    red = colorant"#CB3C33",
)

const PALETTE_DARK = (
    purple = colorant"#B37BCD",
    green = colorant"#4DB339",
    blue = colorant"#6F8CF0",
    red = colorant"#E2574E",
)

"""
    inset_rhombus(origin, u, v, inset)

Return the 4 vertices of the parallelogram spanned by `u` and `v` at `origin`,
shrunk inward perpendicularly from every edge by `inset`.
"""
function inset_rhombus(origin::Point2f, u::Point2f, v::Point2f, inset::Real)
    len_u = hypot(u[1], u[2])
    len_v = hypot(v[1], v[2])
    sinθ = abs(u[1] * v[2] - u[2] * v[1]) / (len_u * len_v)
    δu = inset / (len_u * sinθ)
    δv = inset / (len_v * sinθ)
    return Point2f[
        origin + δu * u + δv * v,
        origin + (1 - δu) * u + δv * v,
        origin + (1 - δu) * u + (1 - δv) * v,
        origin + δu * u + (1 - δv) * v,
    ]
end

"""
    hypercube_faces(palette; inset = 0.048)

Return `(color, vertices)` pairs for the 6 front-facing rhombi of the 4D
hypercube projected onto the regular octagon centered at the origin, with unit
basis vectors and uniform edge inset `inset`.
"""
function hypercube_faces(palette; inset::Real = 0.048)
    # 4 unit basis vectors at 45° intervals (pointing downward from the top vertex)
    e₁ = Point2f(-cosd(22.5), -sind(22.5))
    e₂ = Point2f(-sind(22.5), -cosd(22.5))
    e₃ = Point2f(sind(22.5), -cosd(22.5))
    e₄ = Point2f(cosd(22.5), -sind(22.5))

    # Shift so the projected octagon is centered at (0, 0)
    top = -(e₁ + e₂ + e₃ + e₄) / 2

    # All C(4, 2) = 6 pairs of basis vectors tile the octagonal zonogon
    raw_faces = [
        (palette.purple, top, e₁, e₄),
        (palette.green, top + e₁, e₄, e₂),
        (palette.green, top + e₄, e₁, e₃),
        (palette.blue, top + e₁ + e₄, e₂, e₃),
        (palette.red, top + e₁ + e₂, e₄, e₃),
        (palette.red, top + e₃ + e₄, e₁, e₂),
    ]

    return [(color, inset_rhombus(o, u, v, inset)) for (color, o, u, v) in raw_faces]
end

function make_logo(palette; inset::Real = 0.048, size = (400, 400), margin::Real = 0.2)
    fig = Figure(; size = size, backgroundcolor = :transparent, figure_padding = 0)
    ax = Axis(fig[1, 1]; aspect = DataAspect(), backgroundcolor = :transparent)
    hidespines!(ax)
    hidedecorations!(ax)

    for (color, verts) in hypercube_faces(palette; inset = inset)
        poly!(ax, verts; color = color, strokewidth = 0)
    end

    half_span = cosd(22.5) + sind(22.5) + margin
    limits!(ax, -half_span, half_span, -half_span, half_span)
    return fig
end

assets = joinpath(@__DIR__, "src", "assets")
mkpath(assets)

for (suffix, palette) in (("", PALETTE_LIGHT), ("-dark", PALETTE_DARK))
    fig = make_logo(palette)
    save(joinpath(assets, "logo$suffix.svg"), fig)
    save(joinpath(assets, "logo$suffix.png"), fig; px_per_unit = 2)
end

@info "Saved light and dark logos to $assets"
