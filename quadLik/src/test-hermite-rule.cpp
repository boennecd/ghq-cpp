#include <quadLik/gaussian/hermite-rule.h>
#include <testthat.h>
#include <atomic>
#include <thread>

context("Concurrent Hermite rule cache") {
  test_that("workers share one immutable rule across cache misses") {
    using quadLik::gaussian::hermite_rule;
    std::atomic<bool> ready{false};
    quadLik::gaussian::hermite_rule_view worker{};
    std::thread other([&] {
      ready.store(true);
      worker = hermite_rule(113);
      hermite_rule(121);
    });
    while (!ready.load()) std::this_thread::yield();
    auto main = hermite_rule(113);
    hermite_rule(129);
    other.join();
    expect_true(main.nodes == worker.nodes);
    expect_true(main.weights == hermite_rule(113).weights);
    expect_true(worker.nodes[56] == 0);
  }
}
