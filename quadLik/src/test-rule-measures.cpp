#include <quadLik/quadrature.h>
#include <quadLik/gaussian/hermite.h>
#include <testthat.h>

// A downstream rule can supply its own nodes, weights, and integration measure.
namespace interval_example {
struct legendre_two_point {};
inline void integrate_rule(double *out, legendre_two_point, quadLik::quadrature_problem const &f,
                        quadLik::simple_mem_stack<double> &mem) {
  if (f.n_vars() != 1 || f.n_out() != 1)
    throw std::invalid_argument("This example rule requires one variable and one output");
  double const a = 1 / std::sqrt(3.);
  double const nodes[]{-a, a};
  double values[2];
  f.eval(nodes, 2, values, mem);
  *out = values[0] + values[1];
  f.post_process(out, mem);
}
}

context("Integration measures") {
  test_that("the same integrand gives a Gaussian moment and an interval integral") {
    struct square final : quadLik::quadrature_problem {
      size_t n_vars() const override { return 1; }
      size_t n_out() const override { return 1; }
      void eval(double const *x, size_t n, double *out,
                quadLik::simple_mem_stack<double> &mem) const override {
        mem.reset_to_mark();
        *mem.get(1) = -1.;
        for (size_t i = 0; i < n; ++i) out[i] = x[i] * x[i];
      }
    } f;
    double const a = std::sqrt(0.5), w = std::sqrt(std::acos(-1.)) / 2;
    double const nodes[]{-a, a}, weights[]{w, w};
    quadLik::gaussian::hermite_rule_view normal{nodes, weights, 2};
    quadLik::simple_mem_stack<double> mem;
    double *sentinel = mem.get(1);
    *sentinel = 7.;
    expect_true(std::abs(quadLik::integrate(normal, f, mem)[0] - 1.) < 1e-12);
    auto const interval = quadLik::integrate(interval_example::legendre_two_point{}, f, mem);
    expect_true(std::abs(interval[0] - 2. / 3.) < 1e-12);
    expect_true(*sentinel == 7.);
  }
}
