#include <RcppArmadillo.h>
#include <quadLik/gaussian/hermite.h>
#include <quadLik/gaussian/transform.h>
#include <quadLik/integrand-expected-survival.h>
#include <quadLik/integrand-mixed-mult-logit-term.h>
#include <testthat.h>
#include <quadLik/integrand-weibull-term.h>
#include <quadLik/gaussian/genz-keister-cache.h>

#include <cmath>
#include <random>

namespace {

struct monte_carlo_result {
  double mean;
  double standard_error;
};

template<class Integrand>
monte_carlo_result normal_expectation(Integrand integrand) {
  constexpr std::size_t n_samples = 500000;
  std::mt19937 engine(7831);
  std::normal_distribution<double> normal(0, 1);
  double mean = 0, sum_squared_deviations = 0;

  for(std::size_t i = 1; i <= n_samples; ++i) {
    double const z0 = normal(engine), z1 = normal(engine);
    double const value = integrand(0.8 * z0, 0.3 * z0 + 0.9 * z1);
    double const delta = value - mean;
    mean += delta / i;
    sum_squared_deviations += delta * (value - mean);
  }

  return {mean, std::sqrt(sum_squared_deviations / (n_samples - 1) / n_samples)};
}

// Covariance of the two normal variates used in normal_expectation().
arma::mat const covariance{{0.64, 0.24}, {0.24, 0.90}};

struct hermite_rule {
  arma::vec nodes;
  arma::vec weights;

  explicit hermite_rule(arma::uword order) {
    if(order == 1) {
      nodes.zeros(1);
      weights = {1.};
      return;
    }
    // Independent dense eigensolve for the standard normal measure.
    arma::vec off_diagonal(order - 1);
    for(arma::uword i = 0; i < order - 1; ++i)
      off_diagonal[i] = std::sqrt(i + 1.);
    arma::mat const jacobi = arma::diagmat(off_diagonal, 1) +
                            arma::diagmat(off_diagonal, -1);
    arma::mat eigenvectors;
    if(!arma::eig_sym(nodes, eigenvectors, jacobi))
      throw std::runtime_error("Gauss-Hermite eigendecomposition failed");
    weights = arma::square(eigenvectors.row(0).t());
  }

  quadLik::gaussian::detail::hermite_rule_view data() const {
    return {nodes.memptr(), weights.memptr(), nodes.n_elem};
  }
};

void check_expectation(quadLik::integrand const &problem,
                       monte_carlo_result const &reference,
                       quadLik::simple_mem_stack<double> &mem) {
  hermite_rule const rule(16), refined_rule(24);
  double const estimate = quadLik::integrate(rule.data(), problem, mem)[0];
  double const refined = quadLik::integrate(refined_rule.data(), problem, mem)[0];
  double const quadrature_error = std::abs(estimate - refined);
  double const monte_carlo_error = 6 * reference.standard_error;

  expect_true(quadrature_error < 1e-6);
  expect_true(std::abs(estimate - reference.mean) < quadrature_error + monte_carlo_error);

  double const nested = quadLik::integrate(quadLik::gaussian::make_genz_keister_grid(problem.n_vars(), 12), problem, mem)[0];
  double const nested_fine = quadLik::integrate(quadLik::gaussian::make_genz_keister_grid(problem.n_vars(), 16), problem, mem)[0];
  double const nested_error = std::abs(nested - nested_fine);
  expect_true(nested_error < 2e-6);
  expect_true(std::abs(nested_fine - refined) < 1e-6);
  expect_true(std::abs(nested - reference.mean) < nested_error + monte_carlo_error);

}

} // namespace

context("Gauss-Hermite quadrature agrees with direct Monte Carlo") {
  test_that("expected survival with correlated normal effects") {
    arma::vec const eta{-0.5, 0.2};
    arma::vec const weights{0.4, 0.7};
    arma::mat const design{{1.0, -0.5}, {0.1, 0.7}};

    auto const reference = normal_expectation([](double u0, double u1) {
      double const first = 0.4 * std::exp(-0.5 + u0 - 0.5 * u1);
      double const second = 0.7 * std::exp(0.2 + 0.1 * u0 + 0.7 * u1);
      return std::exp(-first - second);
    });

    quadLik::expected_survival_term<false> const integrand(eta, weights, design);
    quadLik::gaussian::rescale_problem<false> const problem(covariance, integrand);
    quadLik::simple_mem_stack<double> mem;
    quadLik::gaussian::adaptive_problem const adaptive(problem, mem);
    check_expectation(problem, reference, mem);
    check_expectation(adaptive, reference, mem);

    // With two points per dimension, a fallback to the fixed rule would
    // lose the accuracy gain from adaptation for this integrand.
    hermite_rule const coarse(2), refined(24);
    double const expected = quadLik::integrate(refined.data(), problem, mem)[0];
    double const fixed_error =
      std::abs(quadLik::integrate(coarse.data(), problem, mem)[0] - expected);
    double const adaptive_error =
      std::abs(quadLik::integrate(coarse.data(), adaptive, mem)[0] - expected);
    expect_true(adaptive_error < fixed_error / 2);
  }

  test_that("mixed multinomial logit with correlated normal effects") {
    arma::mat const eta{{0.2, -0.4}, {-0.3, 0.5}};
    arma::uvec const categories{0, 2};

    auto const reference = normal_expectation([](double u0, double u1) {
      double const first = 1 / (1 + std::exp(0.2 + u0) + std::exp(-0.3 + u1));
      double const numerator = std::exp(0.5 + u1);
      double const second = numerator / (1 + std::exp(-0.4 + u0) + numerator);
      return first * second;
    });

    quadLik::mixed_mult_logit_term<false> const integrand(eta, categories);
    quadLik::gaussian::rescale_problem<false> const problem(covariance, integrand);
    quadLik::simple_mem_stack<double> mem;
    quadLik::gaussian::adaptive_problem const adaptive(problem, mem);
    check_expectation(problem, reference, mem);
    check_expectation(adaptive, reference, mem);
  }
}

namespace {
// Integrating an indicator reads the quadrature mass at one location.
struct point_indicator : quadLik::integrand {
  std::vector<double> location;
  mutable size_t visits = 0;
  explicit point_indicator(std::vector<double> x) : location(std::move(x)) {}
  size_t n_vars() const override { return location.size(); }
  size_t n_out() const override { return 1; }
  void eval(double const *x, size_t rows, double *out,
            quadLik::simple_mem_stack<double> &) const override {
    for(size_t row = 0; row < rows; ++row) {
      bool match = true;
      for(size_t axis = 0; axis < n_vars(); ++axis)
        if(std::abs(x[row + axis*rows] - location[axis]) > 1e-12) match = false;
      visits += match;
      out[row] = match;
    }
  }
};

void check_node(quadLik::gaussian::genz_keister_grid const &grid, std::vector<double> location,
                double expected_weight) {
  quadLik::simple_mem_stack<double> mem;
  point_indicator indicator(std::move(location));
  auto mass = quadLik::integrate(grid, indicator, mem);
  expect_true(indicator.visits == 1);
  expect_true(std::abs(mass[0] - expected_weight) < 1e-13);
}

struct moments : quadLik::integrand {
  size_t dim;
  std::vector<std::vector<unsigned>> powers;
  mutable size_t post_calls = 0;

  moments(size_t dim, unsigned degree) : dim(dim) {
    std::vector<unsigned> tuple(dim);
    auto enumerate = [&](auto &self, size_t axis, unsigned remaining) -> void {
      if(axis == dim) {
        powers.push_back(tuple);
        return;
      }
      for(unsigned p = 0; p <= remaining; ++p) {
        tuple[axis] = p;
        self(self, axis + 1, remaining - p);
      }
    };
    enumerate(enumerate, 0, degree);
  }

  size_t n_vars() const override { return dim; }
  size_t n_out() const override { return powers.size(); }
  void eval(double const *points, size_t rows, double *out,
            quadLik::simple_mem_stack<double> &) const override {
    for(auto const &tuple : powers)
      for(size_t row = 0; row < rows; ++row) {
        double product = 1;
        for(size_t axis = 0; axis < dim; ++axis)
          product *= std::pow(points[row + rows * axis], tuple[axis]);
        *out++ = product;
      }
  }
  void post_process(double *, quadLik::simple_mem_stack<double> &) const override {
    ++post_calls;
  }
};
}

context("Tensor quadrature workspace") {
  test_that("post-processing can allocate scratch beside a stack-backed result") {
    struct constant : quadLik::integrand {
      size_t n_vars() const override { return 1; }
      size_t n_out() const override { return 1; }
      void eval(double const *, size_t n, double *out,
                quadLik::simple_mem_stack<double> &) const override {
        std::fill_n(out, n, 1.);
      }
      void post_process(double *, quadLik::simple_mem_stack<double> &mem) const override {
        *mem.get(1) = -123.;
      }
    } problem;
    quadLik::simple_mem_stack<double> mem;
    double *result = mem.get(1);
    hermite_rule rule(3);
    double *next;
    {
      quadLik::simple_mem_stack<double>::scope probe(mem);
      next = mem.get(1);
    }
    quadLik::integrate(result, rule.data(), problem, mem);
    expect_true(std::abs(*result - 1.) < 1e-14);
    quadLik::integrate(result, quadLik::gaussian::make_genz_keister_grid(1, 2), problem, mem);
    expect_true(std::abs(*result - 1.) < 1e-14);
    expect_true(mem.get(1) == next);

    quadLik::gaussian::detail::hermite_rule_view empty{nullptr, nullptr, 0};
    CATCH_REQUIRE_THROWS_AS(quadLik::integrate(result, empty, problem, mem), std::invalid_argument);
    expect_true(std::abs(*result - 1.) < 1e-14);
  }
}

context("Nested Genz-Keister quadrature") {
  test_that("level three adds four corners to the level-two cross") {
    struct node_indicators : quadLik::integrand {
      size_t n_vars() const override { return 2; }
      size_t n_out() const override { return 9; }
      void eval(double const *x, size_t n, double *out,
                quadLik::simple_mem_stack<double> &) const override {
        double const a = std::sqrt(3.);
        double const xs[] = {0, a, -a, 0, 0, a, a, -a, -a};
        double const ys[] = {0, 0, 0, a, -a, a, -a, a, -a};
        for(size_t j = 0; j < n_out(); ++j)
          for(size_t i = 0; i < n; ++i)
            out[i + n*j] = std::abs(x[i] - xs[j]) < 1e-14 &&
                           std::abs(x[n+i] - ys[j]) < 1e-14;
      }
    } problem;
    quadLik::simple_mem_stack<double> mem;
    // Level two can refine one axis at a time.
    auto grid = quadLik::gaussian::make_genz_keister_grid(2, 2);
    expect_true(grid.n_points() == 5);
    auto mass = quadLik::integrate(grid, problem, mem);
    expect_true(std::abs(mass[0] - 1./3) < 1e-14);
    for(size_t i = 1; i < 5; ++i)
      expect_true(std::abs(mass[i] - 1./6) < 1e-14);
    for(size_t i = 5; i < 9; ++i) expect_true(mass[i] == 0.);

    // Level three can refine both axes. Multiply the 1D masses
    // (1/6, 2/3, 1/6) to get the nine weights of this particular rule.
    auto square = quadLik::gaussian::make_genz_keister_grid(2, 3);
    expect_true(square.n_points() == 9);
    mass = quadLik::integrate(square, problem, mem);
    expect_true(std::abs(mass[0] - 4./9) < 1e-14);
    for(size_t i = 1; i < 5; ++i)
      expect_true(std::abs(mass[i] - 1./9) < 1e-14);
    for(size_t i = 5; i < 9; ++i)
      expect_true(std::abs(mass[i] - 1./36) < 1e-14);
  }

  test_that("in three dimensions level three adds the twelve edge midpoints") {
    double const a = std::sqrt(3.);
    auto cross = quadLik::gaussian::make_genz_keister_grid(3, 2);
    auto edges = quadLik::gaussian::make_genz_keister_grid(3, 3);
    expect_true(cross.n_points() == 7);   // center and six face centers
    expect_true(edges.n_points() == 19);  // the eight cube corners still lie outside the budget
    check_node(cross, {0, 0, 0}, 0.);
    check_node(edges, {0, 0, 0}, 1./3);
    for(double x : {-a, a}) {
      for(auto const &face : {std::vector<double>{x,0,0}, {0,x,0}, {0,0,x}}) {
        check_node(cross, face, 1./6);
        check_node(edges, face, 1./18);
      }
      for(double y : {-a, a}) {
        check_node(edges, {x,y,0}, 1./36);
        check_node(edges, {x,0,y}, 1./36);
        check_node(edges, {0,x,y}, 1./36);
      }
    }
  }

  test_that("in two dimensions level four adds eight points along the axes") {
    auto grid = quadLik::gaussian::make_genz_keister_grid(2, 4);
    expect_true(grid.n_points() == 17);
    double const a = std::sqrt(3.);
    // Start with the level-three square. On each axis add the difference
    // between the seven-node and three-node one-dimensional rules.
    check_node(grid, {0,0}, 4./9 + 2*(0.458744868257492 - 2./3));
    for(double sign : {-1., 1.}) {
      double const x = sign*a;
      check_node(grid, {x, a}, 1./36);
      check_node(grid, {x,-a}, 1./36);
      for(auto const &[radius, mass] : std::array<std::pair<double,double>,3>{{
            {a, 1./9 + 0.138553274729749 - 1./6},
            {0.741095349994541, 0.131378606983136},
            {4.184956017672732, 0.000695684158369}}}) {
        check_node(grid, {sign*radius,0}, mass);
        check_node(grid, {0,sign*radius}, mass);
      }
    }
  }

  test_that("all sign variants keep their coordinates and weights across batch boundaries") {
    struct signs : quadLik::integrand {
      size_t n_vars() const override { return 5; }
      size_t n_out() const override { return 32; }
      void eval(double const *x, size_t n, double *out,
                quadLik::simple_mem_stack<double> &) const override {
        std::fill_n(out, n * n_out(), 0.);
        for(size_t i = 0; i < n; ++i) {
          size_t mask = 0, j = 0;
          for(; j < n_vars(); ++j) {
            double const coordinate = x[i + j*n];
            if(std::abs(std::abs(coordinate) - std::sqrt(3.)) > 1e-14) break;
            mask = 2*mask + (coordinate < 0);
          }
          if(j == n_vars()) out[i + mask*n] = 1.;
        }
      }
    } problem;
    quadLik::simple_mem_stack<double> mem;
    // At level six the joint first refinement just fits in five dimensions.
    // Each of its 32 off-axis nodes has weight (1/6)^5.
    for(size_t batch : {1u, 7u, 128u}) {
      auto grid = quadLik::gaussian::make_genz_keister_grid(5, 6, batch);
      auto values = quadLik::integrate(grid, problem, mem);
      for(double w : values) expect_true(std::abs(w - std::pow(1./6., 5)) < 1e-16);
    }
  }

  test_that("rule specifications infer the dimension and forward the batch size") {
    using namespace quadLik;
    simple_mem_stack<double> mem;
    moments problem(2, 4);
    auto const tensor = integrate(gaussian::hermite_rule(8), problem, mem, 7);
    auto const grid = gaussian::make_genz_keister_grid(2, 5, 7);
    auto const nested = integrate(grid, problem, mem);
    std::vector<double> out(problem.n_out());
    integrate(out.data(), gaussian::hermite{8}, problem, mem, 7);
    expect_true(out == tensor);
    expect_true(integrate(gaussian::genz_keister{5}, problem, mem, 7) == nested);
    integrate(out.data(), gaussian::genz_keister_cached{5}, problem, mem, 7);
    expect_true(out == nested);
    expect_true(integrate(gaussian::genz_keister_cached{5}, problem, mem, 7) == nested);
    expect_true(problem.post_calls == 6);
    CATCH_REQUIRE_THROWS_AS(integrate(gaussian::hermite{0}, problem, mem), std::invalid_argument);
    CATCH_REQUIRE_THROWS_AS(integrate(gaussian::genz_keister{0}, problem, mem), std::invalid_argument);
    CATCH_REQUIRE_THROWS_AS(integrate(gaussian::genz_keister_cached{17}, problem, mem), std::invalid_argument);
  }

  test_that("the accuracy schedule integrates standard normal moments") {
    quadLik::simple_mem_stack<double> mem;
    for(unsigned level = 1; level <= 16; ++level) {
      for(unsigned d = 1; d <= (level <= 6 ? 3u : 1u); ++d) {
        moments problem(d, 2 * level - 1);
        auto const grid = quadLik::gaussian::make_genz_keister_grid(d, level, 7);
        auto const result = quadLik::integrate(grid, problem, mem);
        expect_true(problem.post_calls == 1);
        for(size_t i = 0; i < result.size(); ++i) {
          double expected = 1.;
          for(auto p : problem.powers[i]) {
            if(p % 2) expected = 0.;
            for(unsigned j = 1; j < p; j += 2) expected *= j;
          }
          // High odd powers can have large absolute summation residuals.
          double scale = 1.;
          for(auto p : problem.powers[i])
            scale *= std::pow(2., p / 2.) * std::tgamma((p + 1.) / 2.) / std::sqrt(arma::datum::pi);
          expect_true(std::abs(result[i] - expected) < 2e-12 * std::max(1., scale));
        }
      }
    }
    expect_true(quadLik::gaussian::make_genz_keister_grid(5, 3).n_points() == 51);
    expect_true(quadLik::gaussian::make_genz_keister_grid(5, 7).n_points() == 2033);
    CATCH_REQUIRE_THROWS_AS(quadLik::gaussian::make_genz_keister_grid(2, 0), std::invalid_argument);
    CATCH_REQUIRE_THROWS_AS(quadLik::gaussian::make_genz_keister_grid(2, 17), std::invalid_argument);
    CATCH_REQUIRE_THROWS_AS(quadLik::gaussian::make_genz_keister_grid(512, 16), std::length_error);
  }

  test_that("Weibull and logit times Weibull agree with independent Gaussian expectations") {
    using namespace quadLik;
    arma::mat const eta{{0.2, -0.4}, {-0.3, 0.5}};
    arma::uvec const categories{0, 2};
    mixed_weibull_term<> weibull(arma::vec{0.8, 1.1}, arma::vec{1, 0}, 1.2,
                                    arma::vec{-0.2, 0.1},
                                    arma::mat{{0.4, -0.12}, {-0.3, 0.2}});
    mixed_mult_logit_term<> logit(eta, categories);
    integrands::likelihood_product combined({&logit, &weibull});
    auto const cluster = [](double u, double v) {
      double const q = std::pow(0.8 / std::exp(-0.2 + 0.4*u - 0.3*v), 1.2);
      double const censored = std::pow(1.1 / std::exp(0.1 - 0.12*u + 0.2*v), 1.2);
      return 1.2 * q / 0.8 * std::exp(-q - censored);
    };
    auto const reference = normal_expectation([&](double u, double v) {
      double const p = cluster(u, v);
      double const p0 = 1. / (1. + std::exp(0.2+u) + std::exp(-0.3+v));
      double const p2 = std::exp(0.5+v) / (1. + std::exp(-0.4+u) + std::exp(0.5+v));
      return p * p0 * p2;
    });
    simple_mem_stack<double> mem;
    gaussian::rescale_problem<> joint(covariance, combined), marginal(covariance, weibull);
    gaussian::adaptive_problem adapted_joint(joint, mem), adapted_marginal(marginal, mem);
    check_expectation(joint, reference, mem);
    check_expectation(adapted_joint, reference, mem);
    auto const density = normal_expectation(cluster);
    check_expectation(marginal, density, mem);
    check_expectation(adapted_marginal, density, mem);
  }

  test_that("fixed and adaptive nested rules integrate all built-in gradient terms") {
    using namespace quadLik;
    arma::vec const z{0.4, -0.3}, offset{-0.5, 0.2}, weights{0.4, 0.7};
    arma::mat const design{{1., -0.5}, {0.1, 0.7}}, eta{{0.2, -0.4}, {-0.3, 0.5}};
    arma::uvec const categories{0, 2};
    mixed_weibull_term<true> weibull(arma::vec{0.8, 1.1}, arma::vec{1, 0}, 1.2,
                                    arma::vec{-0.2, 0.1},
                                    arma::mat{{0.4, -0.12}, {-0.3, 0.2}});
    mixed_mult_logit_term<true> logit(eta, categories);
    expected_survival_term<true> survival(offset, weights, design);
    integrands::likelihood_product combined({&logit, &weibull});
    integrand const *terms[] = {&weibull, &logit, &survival, &combined};
    simple_mem_stack<double> mem;
    hermite_rule ref(36), coarse(32);
    // Independent 2D combination formula, including repeated 1D rules.
    // Evaluate each small tensor product literally, without merged points.
    auto tensor_pair = [&](unsigned i, unsigned j, integrand const &problem) {
      auto half_rule = [](unsigned level) {
        size_t r = 0;
        while(r + 1 < 7 && gaussian::detail::gk_cost[r + 1] < level) ++r;
        return r;
      };
      auto const rx = half_rule(i), ry = half_rule(j);
      std::vector<double> out(problem.n_out()), value(problem.n_out());
      for(int ix = 1 - int(gaussian::detail::gk_half_size[rx]); ix < int(gaussian::detail::gk_half_size[rx]); ++ix)
        for(int iy = 1 - int(gaussian::detail::gk_half_size[ry]); iy < int(gaussian::detail::gk_half_size[ry]); ++iy) {
          double x[] = {std::copysign(gaussian::detail::gk_abscissae[std::abs(ix)], double(ix)) * std::sqrt(2.),
                        std::copysign(gaussian::detail::gk_abscissae[std::abs(iy)], double(iy)) * std::sqrt(2.)};
          double w = gaussian::detail::gk_weights[rx][std::abs(ix)] * gaussian::detail::gk_weights[ry][std::abs(iy)]
                     / arma::datum::pi;
          mem.reset();
          problem.eval(x, 1, value.data(), mem);
          for(size_t h = 0; h < out.size(); ++h) out[h] += w * value[h];
        }
      return out;
    };
    for(auto term : terms) {
      gaussian::rescale_shift_problem<true> model(covariance, z, *term);
      gaussian::adaptive_problem adapted(model, mem);
      auto const target = integrate(ref.data(), adapted, mem);
      auto const check = integrate(coarse.data(), adapted, mem);
      for(auto problem : {static_cast<integrand const *>(&model),
                          static_cast<integrand const *>(&adapted)}) {
        for(unsigned k : {3u, 5u, 7u, 12u, 16u}) {
          CATCH_CAPTURE(k);
          auto grid = gaussian::make_genz_keister_grid(2, k, 11);
          auto result = integrate(grid, *problem, mem);
          std::vector<double> oracle(result.size());
          for(unsigned i = 1; i <= k; ++i) {
            auto plus = tensor_pair(i, k + 1 - i, *problem);
            for(size_t h = 0; h < oracle.size(); ++h) oracle[h] += plus[h];
            if(i < k) {
              auto minus = tensor_pair(i, k - i, *problem);
              for(size_t h = 0; h < oracle.size(); ++h) oracle[h] -= minus[h];
            }
          }
          problem->post_process(oracle.data(), mem);
          for(size_t h = 0; h < result.size(); ++h) {
            CATCH_CAPTURE(h);
            expect_true(std::abs(result[h] - oracle[h]) < 2e-12);
            if(k == 16) {
              expect_true(std::abs(target[h] - check[h]) < 1e-8);
              expect_true(std::abs(result[h] - target[h]) < 2e-5);
            }
          }
        }
      }
    }
  }
}
