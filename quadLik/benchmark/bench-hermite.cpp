#include <quadLik/gaussian/hermite-rule.h>
#include <chrono>
#include <thread>

// [[Rcpp::depends(quadLik)]]
// [[Rcpp::plugins(cpp17)]]
using clock_type = std::chrono::steady_clock;

// Run in a fresh R process for the first lookup of each order.
// [[Rcpp::export(rng = false)]]
double first_lookup_ns(int order) {
  auto start = clock_type::now();
  auto rule = quadLik::gaussian::hermite_rule(order);
  if (!(rule.weights[order / 2] > 0)) throw std::runtime_error("Invalid rule");
  return std::chrono::duration<double, std::nano>(clock_type::now() - start).count();
}

// Return elapsed nanoseconds divided by the total number of lookups.
// Reading the order through volatile keeps each lookup inside the loop.
// [[Rcpp::export(rng = false)]]
double warm_lookup_ns(int order, int other_order, int workers, int repeats) {
  std::vector<std::thread> threads;
  std::vector<double> sums(workers);
  auto start = clock_type::now();
  for (int j = 0; j < workers; ++j) {
    threads.emplace_back([&, j] {
      volatile int orders[2] = {order, other_order};
      double sum = 0;
      for (int i = 0; i < repeats; ++i) {
        int n = orders[i % 2];
        sum += quadLik::gaussian::hermite_rule(n).weights[n / 2];
      }
      sums[j] = sum;
    });
  }
  for (auto &worker : threads) worker.join();
  auto end = clock_type::now();
  for (double sum : sums)
    if (!(sum > 0)) throw std::runtime_error("Invalid checksum");
  return std::chrono::duration<double, std::nano>(end - start).count() / workers / repeats;
}
