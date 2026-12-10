#ifndef QUADLIK_GAUSSIAN_HERMITE_RULE_H
#define QUADLIK_GAUSSIAN_HERMITE_RULE_H

#include "detail/golub-welsch.h"
#include "detail/hermite-data.h"
#include <cstddef>
#include <map>
#include <mutex>

namespace quadLik::gaussian {
struct hermite_rule_view {
  double const * nodes, * weights;
  std::size_t n_nodes;
};

/// Immutable nodes and weights for exp(-x*x), valid for the library lifetime.
inline hermite_rule_view hermite_rule(int order) {
  if (order < 1)
    throw std::invalid_argument("Supply a positive Hermite order");
  auto n = static_cast<std::size_t>(order);
  if (order <= 64) {
    auto offset = n * (n - 1) / 2;
    return {detail::hermite_nodes + offset, detail::hermite_weights + offset, n};
  }

  static thread_local hermite_rule_view recent[8]{};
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
