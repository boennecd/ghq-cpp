#ifndef QUADLIK_BLAS_H
#define QUADLIK_BLAS_H

#include <R_ext/RS.h>

namespace quadLik {
namespace detail {

// Armadillo provides gemv but does not declare dtrmm. Include only this
// declaration to avoid duplicate complex BLAS declarations.
extern "C" void F77_NAME(dtrmm)
  (char const *side, char const *uplo, char const *transa, char const *diag,
   int const *m, int const *n, double const *alpha,
   double const *a, int const *lda, double *b, int const *ldb
#ifdef FC_LEN_T
   , FC_LEN_T, FC_LEN_T, FC_LEN_T, FC_LEN_T
#endif
   );

inline void triangular_multiply
  (char const *side, char const *uplo, char const *transa, char const *diag,
   int const *m, int const *n, double const *alpha,
   double const *a, int const *lda, double *b, int const *ldb) {
  F77_CALL(dtrmm)(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb
#ifdef FC_LEN_T
                  , 1, 1, 1, 1
#endif
                  );
}

} // namespace detail
} // namespace quadLik

#endif
