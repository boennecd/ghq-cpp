// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_GAUSSIAN_HERMITE_RULE_H
#define QUADLIK_GAUSSIAN_HERMITE_RULE_H

#include "detail/golub-welsch.h"
#include "detail/hermite-data.h"
#include <cstddef>
#include <map>
#include <mutex>

namespace quadLik::gaussian {
namespace detail {
struct hermite_rule_view {
  double const * nodes, * weights;
  std::size_t n_nodes;
};
} // namespace detail

/// Only hermite_rule can bind a node count to the underlying arrays.
class prepared_hermite {
  friend prepared_hermite hermite_rule(int);
  prepared_hermite(detail::hermite_rule_view rule)
    : nodes(rule.nodes), weights(rule.weights), n_nodes(rule.n_nodes) {}
public:
  double const *const nodes, *const weights;
  std::size_t const n_nodes;
};

/// Standard-normal nodes and probability weights, valid for the library lifetime.
inline prepared_hermite hermite_rule(int order) {
  if (order < 1)
    throw std::invalid_argument("Supply a positive Hermite order");
  auto n = static_cast<std::size_t>(order);
  if (order <= 64) {
    auto offset = n * (n - 1) / 2;
    return detail::hermite_rule_view{
      detail::hermite_nodes + offset, detail::hermite_weights + offset, n};
  }

  static thread_local detail::hermite_rule_view recent[8]{};
  static thread_local unsigned last = 0, next = 0;
  if (recent[last].n_nodes == n) return recent[last];
  for (unsigned i = 0; i < 8; ++i) {
    if (recent[i].n_nodes == n) {
      last = i;
      return recent[i];
    }
  }
  struct entry {
    std::once_flag ready;
    detail::hermite_data data;
  };
  static std::map<int, entry> cache;
  static std::mutex mutex;
  entry *slot;
  {
    std::lock_guard<std::mutex> lock(mutex);
    slot = &cache[order];
  }
  // Map entries have stable addresses. Different orders can build concurrently.
  std::call_once(slot->ready, [&] { slot->data = detail::golub_welsch(order); });
  last = next;
  next = (next + 1) % 8;
  recent[last] = {slot->data.nodes.data(), slot->data.weights.data(), n};
  return recent[last];
}
} // namespace quadLik::gaussian
#endif
