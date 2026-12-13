#ifndef QUADLIK_GOLUB_WELSCH_H
#define QUADLIK_GOLUB_WELSCH_H

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace quadLik::gaussian::detail {
struct hermite_data {
  std::vector<double> nodes, weights;
};

// The orthonormal Hermite recurrence gives a symmetric tridiagonal Jacobi
// matrix with zero diagonal and subdiagonal sqrt(k/2). Its eigenvalues are
// the nodes. Only the first row of the eigenvectors is needed for weights.
inline hermite_data golub_welsch(int order) {
  if (order < 1)
    throw std::invalid_argument("Supply a positive Hermite order");
  std::vector<long double> d(order), e(order), first(order);
  first[0] = 1;
  for (int i = 1; i < order; ++i)
    e[i - 1] = std::sqrt(i / 2.L);

  // Implicit shifted QL. Apply each plane rotation to the first row.
  for (int l = 0; l < order; ++l) {
    for (int iteration = 0; ; ++iteration) {
      int m = l;
      while (m < order - 1 && std::abs(e[m]) >
             std::numeric_limits<long double>::epsilon() *
             (std::abs(d[m]) + std::abs(d[m + 1])))
        ++m;
      if (m == l) break;
      if (iteration == 100)
        throw std::runtime_error("Hermite eigensolver failed to converge");
      long double g = (d[l + 1] - d[l]) / (2 * e[l]);
      g = d[m] - d[l] + e[l] / (g + std::copysign(std::hypot(g, 1.L), g));
      long double s = 1, c = 1, shift = 0;
      bool split = false;
      for (int i = m - 1; i >= l; --i) {
        long double f = s * e[i], b = c * e[i];
        long double r = std::hypot(f, g);
        e[i + 1] = r;
        if (r == 0) {
          d[i + 1] -= shift;
          e[m] = 0;
          split = true;
          break;
        }
        s = f / r;
        c = g / r;
        g = d[i + 1] - shift;
        r = (d[i] - g) * s + 2 * c * b;
        shift = s * r;
        d[i + 1] = g + shift;
        g = c * r - b;
        long double next = first[i + 1];
        first[i + 1] = s * first[i] + c * next;
        first[i] = c * first[i] - s * next;
      }
      if (!split) {
        d[l] -= shift;
        e[l] = g;
        e[m] = 0;
      }
    }
  }

  std::vector<int> index(order);
  std::iota(index.begin(), index.end(), 0);
  std::sort(index.begin(), index.end(), [&](int a, int b) { return d[a] < d[b]; });
  hermite_data out{std::vector<double>(order), std::vector<double>(order)};
  long double const mass = std::sqrt(std::acos(-1.L));
  for (int i = 0; i <= (order - 1) / 2; ++i) {
    int j = order - 1 - i, a = index[i], b = index[j];
    double node = static_cast<double>((d[b] - d[a]) / 2);
    out.nodes[i] = -node;
    out.nodes[j] = node;
    out.weights[i] = out.weights[j] = static_cast<double>(
      mass * (first[a] * first[a] + first[b] * first[b]) / 2);
  }
  return out;
}
} // namespace quadLik::gaussian::detail
#endif
