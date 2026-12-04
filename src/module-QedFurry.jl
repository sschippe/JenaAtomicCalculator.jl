"""
`module  JAC.QedFurry`
... Furry-picture building blocks for rigorous bound-state QED in JAC. The central object is the bound-electron propagator
    (Dirac--Coulomb Green function) `G_0(E) = [E - H_D (1 - i0)]^-1` for one angular channel (fixed kappa) and one fixed
    local potential, represented on a B-spline grid. This module is the starting point of the one-loop (alpha/pi)
    corrections (self-energy, vacuum polarization) evaluated to all orders in Z*alpha, as laid out in the theory document
    `~/qed-workbench/theory/furry-picture-qed.tex` (Sections 3, 5, 16). The eigenvalue convention of the B-spline Dirac
    problem is kept: the eigenvalues are (E - m c^2) in atomic units, so a free electron sits at 0, the bound states are
    negative and the box continuum starts just above 0; JAC's mass = 1.0 is the electron.
"""
module QedFurry


using  LinearAlgebra, Printf,
       ..Basics, ..Bsplines, ..Defaults, ..HydrogenicIon, ..Nuclear, ..Radial


export  G0Kappa, g0Build, g0Matrix, g0Apply, g0OrbitalArrays, g0MatrixElementGrid


"""
`struct  QedFurry.G0Kappa`
    ... the bound-electron propagator for one angular channel (fixed kappa, fixed local potential) on a B-spline grid. The
        stored spectrum is the COMPLETE spectrum of the kappa block -- bound states, box continuum and the negative-energy
        branch -- B-normalized and re-embedded into the full (nsL+nsS) layout, exactly as Bsplines.diagonalizeLocalMatrix
        returns it. A no-pair projection (positive-energy states only) is deliberately NOT applied here; the diagrams of
        the Furry picture act on the full propagator, and the projection is a property of the external-state space.

    + kappa      ::Int64                   ... the angular channel.
    + grid       ::Radial.Grid             ... the radial grid the splines live on.
    + primitives ::Bsplines.Primitives     ... the B-spline basis (large and small components).
    + A          ::Array{Float64,2}        ... the Dirac + local-potential matrix, full (nsL+nsS) layout.
    + B          ::Array{Float64,2}        ... the overlap matrix, full layout (LL and SS blocks).
    + values     ::Array{Float64,1}        ... the spectrum in units of m c^2, ascending.
    + vectors    ::Vector{Array{Float64,1}}  ... B-normalized eigenvectors, full layout, one per state.
    + keep       ::Vector{Int64}           ... the interior rows/columns (boundary splines dropped, the same
                                               convention Bsplines.diagonalizeLocalMatrix uses).
"""
struct G0Kappa
    kappa      ::Int64
    grid       ::Radial.Grid
    primitives ::Bsplines.Primitives
    A          ::Array{Float64,2}
    B          ::Array{Float64,2}
    values     ::Array{Float64,1}
    vectors    ::Vector{Array{Float64,1}}
    keep       ::Vector{Int64}
end


"""
`QedFurry.g0Build(kappa::Int64, pot::Radial.Potential, primitives::Bsplines.Primitives,
                  storage::Dict{String,Array{Float64,2}}; mass::Float64=1.0)`
    ... assembles the bound propagator for the channel kappa in the local potential pot: the matrices A (Dirac + pot) and
        B (overlap) through Bsplines.generateGalerkinMatrix at zero shift (so A is returned unshifted), the full spectrum
        through Bsplines.diagonalizeLocalMatrix, and the boundary-dropped interior (the keep vector). A G0Kappa is returned.
        The given storage dictionary is reused, so several channels on the same grid and potential share the overlap and
        TtP blocks exactly as the rest of JAC does.
"""
function g0Build(kappa::Int64, pot::Radial.Potential, primitives::Bsplines.Primitives,
                storage::Dict{String,Array{Float64,2}}; mass::Float64=1.0)
    nsL = primitives.grid.nsL;    nsS = primitives.grid.nsS

    sh  = Basics.Subshell(1, kappa)
    A   = Bsplines.generateGalerkinMatrix(sh, 0.0, pot, primitives; mass=mass, storage=storage)
    B   = copy( storage["full-overlap"] )

    dropP, dropQ, trailP, trailQ = Bsplines.boundaryDropCounts(kappa, primitives.grid)
    keep = vcat( collect(dropP+1:nsL-trailP), collect(nsL+dropQ+1:nsL+nsS-trailQ) )

    wc = Bsplines.diagonalizeLocalMatrix(kappa, A, B, primitives)

    return( G0Kappa(kappa, primitives.grid, primitives, copy(A), B, copy(wc.values), wc.vectors, keep) )
end


"""
`QedFurry.g0Matrix(g0::G0Kappa, E)`
    ... the dense (length(keep) x length(keep)) matrix of the propagator on the interior subspace at the (real or complex)
        energy E, in raw B-spline coefficient coordinates:  G(E) = V diag(1/(E - values)) V' B  with the V columns the
        eigenvectors restricted to the interior.  This is the Feynman propagator [E - H_D (1 - i0)]^-1:  it satisfies
        (E B - A) G(E) = B, equivalently (A - E B) G(E) = -B, off the spectrum, which is the module's primary
        self-test.  An Array{Float64,2} (real E) or Array{ComplexF64,2} (complex E) is returned.
"""
function g0Matrix(g0::G0Kappa, E)
    Vk  = g0InteriorVectors(g0)                         # m x m, columns
    Bk  = g0.B[g0.keep, g0.keep]
    return( Vk * Diagonal(1.0 ./ (E .- g0.values)) * Vk' * Bk )
end


"""
`QedFurry.g0Apply(g0::G0Kappa, E, f::Vector{Float64})`
    ... applies the propagator at energy E to the raw coefficient vector f (full layout; only the interior components act):
        G(E) f = V diag(1/(E - values)) V' B f. A full-layout vector is returned, zero outside the interior, which is the
        cheap form for iterative (Krylov) use.
"""
function g0Apply(g0::G0Kappa, E, f::Vector{Float64})
    Vk  = g0InteriorVectors(g0)
    Bk  = g0.B[g0.keep, g0.keep]
    fk  = f[g0.keep]
    yk  = Vk * ( 1.0 ./ (E .- g0.values) ) .* ( Vk' * ( Bk * fk ) )
    y   = zeros(length(f));    y[g0.keep] = yk
    return( y )
end


"""
`QedFurry.g0InteriorVectors(g0::G0Kappa)`
    ... the (length(keep) x length(keep)) matrix whose n-th COLUMN is the n-th eigenvector restricted to the interior
        (the keep rows).  This is the object the propagator factorizes through.  Built explicitly column by column
        because `[ v[n] for n in 1:m ]` would stack the vectors into a Vector{Vector}, not a Matrix.  A
        Matrix{Float64,2} is returned.
"""
function g0InteriorVectors(g0::G0Kappa)
    m   = length(g0.keep)
    Vk  = Matrix{Float64}(undef, m, m)
    for  n = 1:m
        Vk[:,n] = g0.vectors[n][g0.keep]
    end
    return( Vk )
end


"""
`QedFurry.g0OrbitalArrays(g0::G0Kappa, sh::Subshell)`
    ... expands EVERY eigenstate of the channel onto the grid through Bsplines.generateOrbitalFromPrimitives (the
        vectors are already B-normalized, so no re-normalization happens) and stacks the radial components: a tuple
        (P, Q) of (grid.NoPoints x m) arrays, P[i,n] the large and Q[i,n] the small component of state n at grid point i.
        sh only supplies the kappa label of the returned Orbitals. These arrays are the bridge from the eigenvector
        algebra to the coordinate representation, i.e. to the radial integrals the self-energy and the vacuum
        polarization need.
"""
function g0OrbitalArrays(g0::G0Kappa, sh::Basics.Subshell)
    mtp = g0.grid.NoPoints;    m = length(g0.keep)
    P = zeros(mtp, m);    Q = zeros(mtp, m)
    for  n = 1:m
        orb = Bsplines.generateOrbitalFromPrimitives(sh, g0.values[n], mtp, g0.vectors[n], g0.primitives)
        P[:,n] = orb.P[1:mtp];    Q[:,n] = orb.Q[1:mtp]
    end
    return( P, Q )
end


"""
`QedFurry.g0MatrixElementGrid(g0::G0Kappa, E, L1, S1, L2, S2, P, Q)`
    ... the propagator matrix element  <1| G(E) |2>  between two radial test pairs (L1,S1) and (L2,S2) -- full-grid arrays,
        as the self-energy and vacuum-polarization integrands use them -- evaluated through the coordinate representation:
        the spectral sum  sum_n <1|n> <n|2> / (E - eps_n)  with the overlaps on the grid quadrature. P, Q are the
        g0OrbitalArrays of the channel. A Float64 (real E) or ComplexF64 (complex E) is returned. This route is
        independent of the eigenvector algebra behind g0Matrix, which is why the two are cross-checked in the test frame.
"""
function g0MatrixElementGrid(g0::G0Kappa, E, L1, S1, L2, S2, P, Q)
    w   = g0.grid.wr
    m1  = P' * ( w .* L1 ) + Q' * ( w .* S1 )
    m2  = P' * ( w .* L2 ) + Q' * ( w .* S2 )
    return( dot(m1, m2 ./ (E .- g0.values)) )
end

end  # module
