// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_BLAS_H
#define QUADLIK_BLAS_H

#include <armadillo>

namespace quadLik {
namespace detail {

// Armadillo provides gemv but does not declare dtrmm. Include only this
// declaration to avoid duplicate complex BLAS declarations.
#ifdef ARMA_BLAS_CAPITALS
  #define QUADLIK_DTRMM arma_fortran_sans_prefix(DTRMM)
#else
  #define QUADLIK_DTRMM arma_fortran_sans_prefix(dtrmm)
#endif

extern "C" void QUADLIK_DTRMM
  (char const *side, char const *uplo, char const *transa, char const *diag,
   int const *m, int const *n, double const *alpha,
   double const *a, int const *lda, double *b, int const *ldb
#ifdef ARMA_USE_FORTRAN_HIDDEN_ARGS
   , arma::blas_len, arma::blas_len, arma::blas_len, arma::blas_len
#endif
   );

inline void triangular_multiply
  (char const *side, char const *uplo, char const *transa, char const *diag,
   int const *m, int const *n, double const *alpha,
   double const *a, int const *lda, double *b, int const *ldb) {
  QUADLIK_DTRMM(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb
#ifdef ARMA_USE_FORTRAN_HIDDEN_ARGS
                  , 1, 1, 1, 1
#endif
                  );
}

#undef QUADLIK_DTRMM

} // namespace detail
} // namespace quadLik

#endif
