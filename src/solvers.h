/**
 * @file solvers.h
 * @brief Sparse Cholesky factorization typedef.
 *
 * Every real symmetric PSD solve in the pipeline (stripe energy matrix,
 * Hodge-projection face Laplacian, defect-patch face Laplacian,
 * FacePoissonSolver for interactive singularity edits) uses the same
 * factorization type via `SpdSolver`.
 *
 * When built with CHOLMOD (Homebrew `suite-sparse` or equivalent),
 * `SpdSolver` resolves to `Eigen::CholmodSupernodalLLT` — supernodal LLT
 * with METIS fill-reducing ordering, typically 5–10× faster than
 * `SimplicialLDLT` on meshes of |V| ≳ 5 000. Without CHOLMOD we fall back
 * to Eigen's own `SimplicialLDLT`, so the build stays portable.
 *
 * Requirement on callers: the matrix must be strictly positive definite,
 * which every call site ensures by adding a tiny diagonal regularization
 * (`trace(M) · 1e-12 / N` or similar) before factorization.
 */
#pragma once

#include "mesh.h"

#ifdef QUADS_HAS_CHOLMOD
#include <Eigen/CholmodSupport>
using SpdSolver = Eigen::CholmodSupernodalLLT<SpMat>;
// Complex Hermitian PSD solver for the cross-field connection Laplacian.
// Simplicial LDLT rather than supernodal LLT: the connection Laplacian is
// only PSD (its spectrum hits zero at smooth unbranched configurations),
// and supernodal LLT rejects borderline pivots with "not positive
// definite" on large meshes (observed on rocker-arm). LDLT's signed-
// diagonal pivoting handles the same matrices without complaint and is
// only marginally slower.
using HermSpdSolver = Eigen::CholmodSimplicialLDLT<SpMatC>;
#else
#include <Eigen/SparseCholesky>
#include <Eigen/SparseLU>
using SpdSolver = Eigen::SimplicialLDLT<SpMat>;
using HermSpdSolver = Eigen::SparseLU<SpMatC>;
#endif
