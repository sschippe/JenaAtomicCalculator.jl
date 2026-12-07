"""
`module  JAC.QedFurry`
... Furry-picture building blocks for rigorous bound-state QED in JAC. The central object is the bound-electron propagator
    (Dirac--Coulomb Green function) `G_0(E) = [E - H_D (1 - i0)]^-1` for one angular channel (fixed kappa) and one fixed
    local potential, represented on a B-spline grid. The second building block is the renormalized free self-energy and
    vertex operators, freeSigmaAB/freeVertexC/freeGammaRmu (Eqs. A5--A7 and B2--B20 of Yerokhin and Shabaev, PRA 60,
    800 (1999)), which together with the bound propagator are the starting point of the one-loop (alpha/pi) corrections
    (self-energy, vacuum polarization) evaluated to all orders in Z*alpha, as laid out in the theory document
    `~/qed-workbench/theory/furry-picture-qed.tex` (Sections 3--5, 15). The eigenvalue convention of the B-spline Dirac
    problem is kept: the eigenvalues are (E - m c^2) in atomic units, so a free electron sits at 0, the bound states are
    negative and the box continuum starts just above 0; JAC's mass = 1.0 is the electron.
"""
module QedFurry


using  LinearAlgebra, Printf,
       ..Basics, ..Bsplines, ..Defaults, ..HydrogenicIon, ..Nuclear, ..Radial


export  G0Kappa, g0Build, g0Matrix, g0Apply, g0OrbitalArrays, g0MatrixElementGrid,
         freeSigmaAB, freeSigmaOp, freeVertexC, freeVertexCoeffs, freeGammaRmu, wardResidual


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


# ============================================================================
# Free QED building blocks (step 2 of the one-loop program).  The renormalized
# free self-energy and vertex operators in the Feynman gauge, in the final
# finite form of Appendix A and B of Yerokhin and Shabaev, Phys. Rev. A 60,
# 800 (1999) (Eqs. A5-A7 and B2-B20; the UV pieces delta_m and
# (alpha/4pi)*Delta_eps*(pslash - m) / gamma^mu cancel between the zero- and
# one-potential terms and are not needed numerically).  Natural units; the mass
# parameter m defaults to 1.0 (the electron).  Everything is ComplexF64 so the
# logarithmic branch structure (rho < 0, Y in (-1, 0)) is carried consistently;
# for bound-state applications (eps^2 - p^2 <= m^2) the imaginary parts vanish.
#
# NOTE (07.12.2026): the vertex assembly in freeGammaRmu must stay inside ONE
# parenthesized expression: a source line ending in a closing paren is a
# complete statement in Julia, so continuation lines starting with "+" (the C,
# D and H terms of Eq. (B3)) would be evaluated as throwaway statements and
# silently dropped.  The first version had exactly this defect (the C, D and H
# terms were missing); it was caught by the LAW-5 Ward-structure test.
#
# WARD IDENTITY (07.12.2026): the identity
#     q_mu Gamma_R^mu(p',p) = Sigma_R(p) - Sigma_R(p')
# for the UV-finite remainders of the source now holds to machine precision
# (<= 2e-18) at all tested momenta in the physical region (pbar^2 and pbar'^2
# below m^2, in arbitrary direction).  Getting there took out TWO errors of
# this module: (i) the first GAM2/GAM3 block carried GAM2 = gamma^3 and a GAM3
# that commutes with GAM0 (not a Dirac matrix) -- the identity then held in the
# xy-plane and failed by O(1e-3) for any z component; (ii) the first b(rho)
# carried (2+rho) where the source's Eq. (A7) prints (2-rho).  Above pbar^2 =
# m^2 (unphysical momenta) the logarithmic branch conventions of the printed
# functions no longer obey the identity; the one-potential term never leaves
# the physical region (there pbar^2 = eps_a^2 - p^2 with eps_a < m).  Further
# note: the source's Eq. (B2) prints the UV pole of the vertex with the sign
# opposite to the one the Ward identity requires together with Eq. (A3) -- a
# misprint; the finite remainders are unaffected.
# ============================================================================

# Dirac matrices in the standard representation; pslash = gamma_mu p^mu with
# the metric (+---):  pslash = eps*GAM0 - px*GAM1 - py*GAM2 - pz*GAM3.
# NOTE (07.12.2026): the first version of this block carried GAM2 = gamma^3 (the
# real matrix) and a GAM3 that COMMUTES with GAM0 -- not a Dirac matrix at all
# (gamma^0 GAM3 + GAM3 gamma^0 != 0).  The Ward-identity test (LAW 5) held for
# momenta in the xy-plane and failed by O(1e-3) for any z component, which
# exposed the error.  The matrices below are the standard representation:
# GAM2 = [[0, sigma^2], [-sigma^2, 0]] (complex), GAM3 = [[0, sigma^3], [-sigma^3, 0]].
const GAM0 = [1 0 0 0; 0 1 0 0; 0 0 -1 0; 0 0 0 -1]
const GAM1 = [0 0 0 1; 0 0 1 0; 0 -1 0 0; -1 0 0 0]
const GAM2 = [0 0 0 -1im; 0 0 1im 0; 0 1im 0 0; -1im 0 0 0]
const GAM3 = [0 0 1 0; 0 0 0 -1; -1 0 0 0; 0 1 0 0]
const GAMMAS = (GAM0, GAM1, GAM2, GAM3)
const ID4 = Matrix{ComplexF64}(I, 4, 4)

function pslash(eps, px, py, pz)
    return( eps*GAM0 - px*GAM1 - py*GAM2 - pz*GAM3 )
end


"""
`QedFurry.freeSigmaAB(eps, p; m=1.0)`
    ... the scalar coefficients of the renormalized free self-energy operator,
        Sigma_R^(0)(p) = (alpha/4pi) * ( a*I4 + b*pslash ),  Eq. (A5) of
        Ref. [Yerokhin1999], with  rho = (m^2 - eps^2 + p^2)/m^2,
        a = 2m [1 + 2 rho/(1-rho) ln rho],   b = -(2-rho)/(1-rho) [1 + rho/(1-rho) ln rho].
        (The second factor of the printed Eq. (A7) is (2-rho), not (2+rho); with (2+rho) the
        Ward identity of the UV-finite remainders is violated by O(alpha/4pi), while with
        (2-rho) it holds to machine precision for pbar^2, pbar'^2 < m^2 -- measured
        07.12.2026.)  The on-shell limit rho -> 0 (a -> 2m, b -> -2, so Sigma_R -> 0) is
        returned explicitly below |rho| < 1e-12 to avoid the 0*ln(0) form.
        A tuple (a, b) of ComplexF64 is returned.
"""
function freeSigmaAB(eps::Real, p::Real; m::Real=1.0)
    rho = (m*m - eps*eps + p*p)/(m*m)
    if  abs(rho) < 1.0e-12
        return( 2m + 0im, -2.0 + 0im )
    end
    z = Complex(rho)
    a = 2m * (1.0 + 2rho/(1.0-rho) * log(z))
    b = (rho-2.0)/(1.0-rho) * (1.0 + rho/(1.0-rho) * log(z))
    return( a, b )
end


"""
`QedFurry.freeSigmaOp(eps, px, py, pz; m=1.0)`
    ... the 4x4 ComplexF64 matrix of the renormalized free self-energy operator
        (WITHOUT the overall alpha/4pi factor):  a*I4 + b*pslash.
"""
function freeSigmaOp(eps::Real, px::Real, py::Real, pz::Real; m::Real=1.0)
    a, b = freeSigmaAB(eps, hypot(px, py, pz); m=m)
    return( a*ID4 + b*pslash(eps, px, py, pz) )
end


"""
`QedFurry.freeVertexC(eps, p, epsp, pp, xi; m=1.0, ngl=200)`
    ... the seven one-dimensional Feynman-parameter integrals C0, C11, C12, C21,
        C22, C23, C24 of Eqs. (B12)-(B15) of Ref. [Yerokhin1999], with
        p = |p|, pp = |p'| the three-momenta, xi = cos(angle(p, p')), and
            Df(y) = (y pbar' + (1-y) pbar)^2  the FOUR-vector square, i.e.
            y^2 pbar'^2 + 2 y (1-y) (pbar'.pbar) + (1-y)^2 pbar^2,  where pbar^2 = eps^2 - p^2,
            pbar'.pbar = epsp*eps - pp*p*xi.  (The printed (y p' + (1-y) p)^2 of the source denotes this
            four-vector quantity in vector notation.)
            Y(y)  = (m^2 - y pbar'^2 - (1-y) pbar^2) / Df(y),   X = 1 + 1/Y,
        where pbar^2 = eps^2 - p^2 and pbar'^2 = epsp^2 - pp^2 are the
        four-momentum squares, and C24 integrates ln(1 - y(1-y) q^2/m^2) with
        q^2 = pbar'^2 + pbar^2 - 2 (epsp eps - pp p xi).  The integration
        interval is split at the points where Y = 0 (integrable logarithmic
        singularity) and where Y = -1 (logarithmic branch point); the complex
        logarithm is used throughout.  A 7-tuple of ComplexF64 is returned.
"""
function freeVertexC(eps::Real, p::Real, epsp::Real, pp::Real, xi::Real; m::Real=1.0, ngl::Int64=200)
    pbar2  = eps*eps  - p*p
    pbarp2 = epsp*epsp - pp*pp
    pbarp  = epsp*eps - pp*p*xi
    q2     = pbarp2 + pbar2 - 2.0*pbarp
    # the denominator of (B12)-(B15) is the FOUR-vector square (y pbar' + (1-y) pbar)^2:
    # the spatial xi-dependence cancels against the four-momentum dot product in the k-integral,
    # leaving y^2 pbar'^2 + 2 y (1-y) pbar'.pbar + (1-y)^2 pbar^2
    Df(y)  = y*y*pbarp2 + 2.0*y*(1.0-y)*pbarp + (1.0-y)*(1.0-y)*pbar2
    Yf(y)  = (m*m - y*pbarp2 - (1.0-y)*pbar2)/Df(y)
    Lf(y)  = log(Complex(1.0 + 1.0/Yf(y)))

    # singular points in (0, 1):  Y = 0  (linear in y) and Y = -1  (cubic); at both, ln X
    # has an integrable logarithmic singularity (at Y = -1 the log also crosses its branch cut)
    ys = Float64[]
    if  abs(pbarp2 - pbar2) > 1.0e-14
        y0 = (m*m - pbar2)/(pbarp2 - pbar2)
        if  y0 > 1.0e-10  &&  y0 < 1.0 - 1.0e-10    push!(ys, y0)    end
    end
    Ny(y) = m*m - y*pbarp2 - (1.0-y)*pbar2 + Df(y)     # numerator of (Y + 1)
    nscan = 400
    yprev = 0.0;    fprev = Ny(0.0)
    for  i = 1:nscan
        yi = i/nscan;    fi = Ny(yi)
        if  fprev == 0.0    push!(ys, yprev)
        elseif  fi == 0.0   push!(ys, yi)
        elseif  sign(fprev) != sign(fi)
            lo, hi, flo = yprev, yi, fprev
            for  it = 1:60
                mid = 0.5*(lo+hi);    fm = Ny(mid)
                if  sign(fm) == sign(flo)    lo, flo = mid, fm    else    hi = mid    end
            end
            push!(ys, 0.5*(lo+hi))
        end
        yprev, fprev = yi, fi
    end
    ys = unique(round.(ys; digits=12))
    bounds = vcat(0.0, sort(ys), 1.0)

    # the integrands of (B12)-(B15) with the column factors of (B13)/(B14) as printed:
    # int0 -> C0;  int1, int2 -> (C11, C12) with factors y, (1-y);
    # int3, int4, int5 -> (C21, C22, C23) with factors y^2, (1-y)^2, y(1-y);  int6 -> C24
    int0(y) = -Lf(y)/Df(y)
    int1(y) = y * (1.0 - Yf(y)*Lf(y))/Df(y)
    int2(y) = (1.0-y) * (1.0 - Yf(y)*Lf(y))/Df(y)
    int3(y) = y*y * (-0.5 + Yf(y) - Yf(y)^2*Lf(y))/Df(y)
    int4(y) = (1.0-y)^2 * (-0.5 + Yf(y) - Yf(y)^2*Lf(y))/Df(y)
    int5(y) = y*(1.0-y) * (-0.5 + Yf(y) - Yf(y)^2*Lf(y))/Df(y)
    int6(y) = -log(Complex(1.0 - y*(1.0-y)*q2/(m*m)))

    acc = [0.0im, 0.0im, 0.0im, 0.0im, 0.0im, 0.0im, 0.0im]
    fns = (int0, int1, int2, int3, int4, int5, int6)
    # GridGL(GridGaussLegendreFinite(), a, b, ngl) returns nodes ALREADY mapped to [a, b],
    # so no additional linear transform is applied here (measured 04.12.2026: a second,
    # redundant mapping silently integrated only the upper half of the interval)
    for  s2 = 1:length(bounds)-1
        a, b = bounds[s2], bounds[s2+1]
        if  b - a < 1.0e-13    continue    end
        gl  = Radial.GridGL(Radial.GridGaussLegendreFinite(), a, b, ngl)
        for  j = 1:gl.nt
            y = gl.t[j]
            for  k = 1:7
                acc[k] += gl.wt[j]*fns[k](y)
            end
        end
    end
    return( acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7] )
end

"""
`QedFurry.freeVertexCoeffs(eps, p, epsp, pp, xi; m=1.0)`
    ... the vertex coefficients A, B1, B2, C1, C2, D, H1, H2 of Eqs. (B4)-(B11)
        of Ref. [Yerokhin1999] (note B2 = C1 by the printed identities), built
        from freeVertexC.  A tuple of eight ComplexF64 is returned.
"""
function freeVertexCoeffs(eps::Real, p::Real, epsp::Real, pp::Real, xi::Real; m::Real=1.0)
    C0, C11, C12, C21, C22, C23, C24 = freeVertexC(eps, p, epsp, pp, xi; m=m)
    pbar2  = eps*eps  - p*p
    pbarp2 = epsp*epsp - pp*pp
    pbarp  = epsp*eps - pp*p*xi
    A  = C24 - 2.0 + pbarp2*C11 + pbar2*C12 + 4.0*pbarp*(C0+C11+C12) + m*m*(-2.0*C0+C11+C12)
    B1 = -4.0*(C11+C21)
    B2 = -4.0*(C0+C11+C12+C23)
    C1 = -4.0*(C0+C11+C12+C23)
    C2 = -4.0*(C12+C22)
    D  = 2.0*(C0+C11+C12)
    H1 = 4.0*m*(C0 + 2.0*C11)
    H2 = 4.0*m*(C0 + 2.0*C12)
    return( A, B1, B2, C1, C2, D, H1, H2 )
end


"""
`QedFurry.freeGammaRmu(eps, px, py, pz, epsp, ppx, ppy, ppz; m=1.0, alpha=Defaults.getDefaults("alpha"))`
    ... the four 4x4 ComplexF64 matrices of the renormalized free vertex
        Gamma_R^mu(p', p) = (alpha/4pi) { A gamma^mu + pslash'(B1 p'^mu + B2 p^mu)
        + pslash(C1 p'^mu + C2 p^mu) + D pslash' gamma^mu pslash + H1 p'^mu + H2 p^mu }
        (Eq. (B3) of Ref. [Yerokhin1999]), INCLUDING the factor alpha/4pi, with
        p^mu = (eps, -px, -py, -pz) and p'^mu = (epsp, -ppx, -ppy, -ppz) for the
        metric (+---).  A tuple of four Matrix{ComplexF64} is returned.
"""
function freeGammaRmu(eps::Real, px::Real, py::Real, pz::Real,
                      epsp::Real, ppx::Real, ppy::Real, ppz::Real;
                      m::Real=1.0, alpha::Real=Defaults.getDefaults("alpha"))
    p  = hypot(px, py, pz);    pp = hypot(ppx, ppy, ppz)
    xi = (p*pp > 1.0e-30) ? (px*ppx + py*ppy + pz*ppz)/(p*pp) : 1.0
    (A, B1, B2, C1, C2, D, H1, H2) = freeVertexCoeffs(eps, p, epsp, pp, xi; m=m)
    ps  = pslash(eps, px, py, pz)
    psp = pslash(epsp, ppx, ppy, ppz)
    pmu  = ComplexF64[eps,  px,  py,  pz]
    pAmu = ComplexF64[epsp, ppx, ppy, ppz]
    pref = Complex(alpha)/(4pi)
    out = Array{Matrix{ComplexF64}}(undef, 4)
    for  mu = 0:3
        gam  = GAMMAS[mu+1]
        # NOTE: the whole sum must stay inside one parenthesized expression: a line ending in a
        # complete expression (a closing paren) terminates the statement, and a following line
        # starting with "+" would be evaluated and silently discarded (measured 07.12.2026).
        Gm   =  ( A*gam + psp*(B1*pAmu[mu+1] + B2*pmu[mu+1])
               + ps*(C1*pAmu[mu+1] + C2*pmu[mu+1])
               + D*(psp*gam*ps)
               + H1*pAmu[mu+1]*ID4
               + H2*pmu[mu+1]*ID4 )
        out[mu+1] = pref*Gm
    end
    return( out[1], out[2], out[3], out[4] )
end


"""
`QedFurry.wardResidual(eps, px, py, pz, epsp, ppx, ppy, ppz; m=1.0, alpha=...)`
    ... the Ward-identity residual  q_mu Gamma_R^mu(p',p) - Sigma_R^(0)(p)
        + Sigma_R^(0)(p')  as a 4x4 ComplexF64 matrix, with q = p' - p contracted
        as  q^0 Gamma^0 - q . Gamma.  With the corrected b(rho) of Eq. (A7) the
        identity holds to machine precision in the physical region (pbar^2 and
        pbar'^2 below m^2); it fails for momenta above m^2 where the printed
        logarithmic branch conventions differ from the identity's analytic
        continuation (see the WARD IDENTITY note above the free-block header).
        LAW 5 of the test frame asserts the identity at physical momenta; the
        one-potential term of the self-energy never leaves the physical region.
"""
function wardResidual(eps::Real, px::Real, py::Real, pz::Real,
                      epsp::Real, ppx::Real, ppy::Real, ppz::Real;
                      m::Real=1.0, alpha::Real=Defaults.getDefaults("alpha"))
    G0m, G1m, G2m, G3m = freeGammaRmu(eps, px, py, pz, epsp, ppx, ppy, ppz; m=m, alpha=alpha)
    q0 = epsp - eps
    qv = (ppx - px, ppy - py, ppz - pz)
    LHS = q0*G0m - qv[1]*G1m - qv[2]*G2m - qv[3]*G3m
    pref = Complex(alpha)/(4pi)
    RHS = pref*( freeSigmaOp(eps, px, py, pz; m=m) - freeSigmaOp(epsp, ppx, ppy, ppz; m=m) )
    return( LHS - RHS )
end

end  # module
