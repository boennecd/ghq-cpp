// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_GENZ_KEISTER_CACHE_H
#define QUADLIK_GENZ_KEISTER_CACHE_H

#include "genz-keister.h"
#include <atomic>
#include <deque>
#include <map>
#include <memory>
#include <mutex>

namespace quadLik::gaussian {
namespace detail {
using grid_key = std::array<size_t, 3>;
using grid_handle = std::shared_ptr<const genz_keister_grid>;

class gk_cache {
  struct entry { grid_handle grid; size_t bytes; };
  // Shared ownership of one immutable grid and its charge against the budget.

  std::map<grid_key, entry> entries;
  // Retained grids indexed by dimension, level and batch size.

  std::deque<grid_key> fifo;
  // Insertion order, with the next eviction at the front.

  std::mutex mutex;
  // Protects the index, eviction queue, accounting and clear counter.

  const size_t limit;
  // Maximum charged bytes retained by this cache.

  size_t used = 0;
  // Sum of the charges of all retained entries.

  std::atomic<size_t> generation{0};
  // Evictions and clears advance the epoch checked by worker-local weak handles.

  size_t clears = 0;
  // Detects a clear during construction so an older miss cannot repopulate the cache.


public:
  struct local_hits {
    struct slot { grid_key key{}; std::weak_ptr<const genz_keister_grid> grid; };
    std::array<slot, 2> slots{};
    size_t generation = 0, next = 0;
  };

  explicit gk_cache(size_t limit) : limit(limit) {}

  // local belongs to this cache and this worker. A null pointer uses map lookup.
  grid_handle get(grid_key key, local_hits *local) {
    if(local && local->generation == generation.load(std::memory_order_acquire)) {
      for(auto const &slot : local->slots) if(slot.key == key) {
        if(auto grid = slot.grid.lock()) return grid;
      }
    }

    auto remember = [&](grid_handle const &grid) {
      // Called only under mutex, after a successful map lookup or insertion.
      if(local) {
        auto epoch = generation.load(std::memory_order_relaxed);
        if(local->generation != epoch) {
          *local = {};
          local->generation = epoch;
        }
        local->slots[local->next] = {key, grid};
        local->next = (local->next + 1) % local->slots.size();
      }
      return grid;
    };
    size_t before_build;
    {
      std::lock_guard<std::mutex> lock(mutex);
      auto found = entries.find(key);
      if(found != entries.end()) return remember(found->second.grid);
      before_build = clears;
    }

    auto grid = std::make_shared<const genz_keister_grid>(make_genz_keister_grid(key[0], key[1], key[2]));
    // Charge retained coordinate/weight payload plus an allowance for index metadata.
    size_t const bytes = grid->storage_bytes() + sizeof(entry) + 2*sizeof(grid_key) + 8*sizeof(void*);
    if(bytes > limit) return grid;
    std::lock_guard<std::mutex> lock(mutex);
    if(before_build != clears) return grid;
    auto found = entries.find(key);
    if(found != entries.end()) return remember(found->second.grid);
    bool evicted = false;
    while(used > limit - bytes) {
      auto victim = entries.find(fifo.front());
      used -= victim->second.bytes;
      entries.erase(victim);
      fifo.pop_front();
      evicted = true;
    }
    if(evicted) generation.fetch_add(1, std::memory_order_release);
    fifo.push_back(key);
    try {
      entries.emplace(key, entry{grid, bytes});
    } catch(...) {
      fifo.pop_back();
      throw;
    }
    used += bytes;
    return remember(grid);
  }

  void clear() {
    decltype(entries) retired;
    decltype(fifo) order;
    {
      std::lock_guard<std::mutex> lock(mutex);
      // Detach under the lock. The old containers release their owners after unlocking.
      retired.swap(entries);
      order.swap(fifo);
      used = 0;
      ++clears;
      generation.fetch_add(1, std::memory_order_release);
    }
  }
};

inline gk_cache &shared_gk_cache() {
  static gk_cache instance(100000000);
  return instance;
}
} // namespace detail

/// Acquire a shared, immutable grid. Worker-local hits bypass the map mutex.
inline std::shared_ptr<const genz_keister_grid>
cached_genz_keister(size_t dim, size_t level, size_t target_size = default_batch_size) {
  static thread_local detail::gk_cache::local_hits local;
  return detail::shared_gk_cache().get({dim, level, target_size}, &local);
}

/// Release the cache's ownership; handles already acquired remain valid.
inline void clear_genz_keister_cache() {
  detail::shared_gk_cache().clear();
}
/// Acquire a shared grid for this level, dimension and batch size.
struct genz_keister_cached {
  std::size_t level;
};

inline void integrate_rule(double *out, genz_keister_cached rule,
                           integrand const &problem, simple_mem_stack<double> &mem,
                           std::size_t target_size = default_batch_size) {
  auto const grid = cached_genz_keister(problem.n_vars(), rule.level, target_size);
  integrate_rule(out, *grid, problem, mem);
}

} // namespace quadLik::gaussian
#endif
