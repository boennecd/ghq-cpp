#include <quadLik/gaussian/hermite-rule.h>
#include <testthat.h>
#include <atomic>
#include <cmath>
#include <limits>
#include <thread>
#include <vector>

namespace {
void check_hermite_rule(int order) {
  CATCH_CAPTURE(order);
  auto const rule = quadLik::gaussian::hermite_rule(order);
  expect_true(rule.n_nodes == static_cast<std::size_t>(order));

  // Normalize each contribution by Gamma(k + 1/2), the exact moment
  // of degree 2k. Updating the ratio avoids forming large powers.
  std::vector<long double> moments(order, 0);
  long double const mass = std::sqrt(std::acos(-1.L));
  for (int i = 0; i < order; ++i) {
    CATCH_CAPTURE(i);
    long double const x = rule.nodes[i];
    int const mirror = order - 1 - i;
    expect_true(x == -rule.nodes[mirror]);
    expect_true(rule.weights[i] == rule.weights[mirror]);
    expect_true(rule.weights[i] > 0);
    if (i > 0)
      expect_true(rule.nodes[i - 1] < x);

    long double term = rule.weights[i] / mass;
    moments[0] += term;
    for (int k = 1; k < order; ++k) {
      term *= x * x / (k - 0.5L);
      moments[k] += term;
    }
  }
  for (int k = 0; k < order; ++k) {
    CATCH_CAPTURE(k);
    expect_true(std::abs(moments[k] - 1) < 2e-12L);
  }
}
}

context("Gauss-Hermite rules") {
  test_that("nodes and weights integrate every even degree through 2n - 2") {
    for (int order = 1; order <= 65; ++order)
      check_hermite_rule(order);
    for (int order : {80, 128, 256})
      check_hermite_rule(order);
  }

  test_that("the one-dimensional Gaussian integral converges with order") {
    long double const exact = std::sqrt(std::acos(-1.L) / 2);
    long double previous = std::numeric_limits<long double>::infinity();
    for (int order : {1, 2, 4, 8, 16, 32, 64, 65, 96}) {
      CATCH_CAPTURE(order);
      auto const rule = quadLik::gaussian::hermite_rule(order);
      long double value = 0;
      for (std::size_t i = 0; i < rule.n_nodes; ++i) {
        long double const x = rule.nodes[i];
        value += rule.weights[i] * std::exp(-x * x);
      }
      long double const error = std::abs(value - exact);
      expect_true(error <= previous + 8 * std::numeric_limits<double>::epsilon());
      previous = error;
    }
    expect_true(previous < 1e-14L);
  }
}

context("Concurrent Hermite rule cache") {
  test_that("workers share one immutable rule across cache misses") {
    using quadLik::gaussian::hermite_rule;
    std::atomic<bool> ready{false};
    double const *worker_nodes = nullptr;
    std::thread other([&] {
      ready.store(true);
      worker_nodes = hermite_rule(113).nodes;
      hermite_rule(121);
    });
    while (!ready.load()) std::this_thread::yield();
    auto main = hermite_rule(113);
    hermite_rule(129);
    other.join();
    expect_true(main.nodes == worker_nodes);
    expect_true(main.weights == hermite_rule(113).weights);
    expect_true(worker_nodes[56] == 0);
  }
}
