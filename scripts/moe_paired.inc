// Included in Splash 1.9.0 timing() after the stock tiles warmup.
// Keep the weights fixed and vary the activation and routing seeds only.
{
  using Tile = splash::ops::MoeExpertTile;
  if (splash::ops::KernelCalibration::of(backend.capabilities()).matmulLanes !=
      splash::ops::MatmulLanes::Quads)
    throw std::runtime_error("matrix tiles unavailable on this GPU");
  const char *names[] = {"m8", "m32", "matrix", "wide", "default"};
  for (uint32_t seed : {9u, 19u, 29u})
    for (uint32_t rows : {8u, 16u, 32u, 64u, 128u, 256u, 257u, 512u, 1024u})
      for (Routing routing : {Routing::Random, Routing::Pooled}) {
        const auto config = plans.moe(shape, routerFormat, rows, splash::ops::StepKind::Prefill).configuration();
        const char *stock = config.chainedPasses ? "chained" :
            config.matrixTile ? (config.downColumnTiles == 1 ? "matrix" : "wide") :
            config.expertTile == Tile::M8 ? "m8" : "m32";
        std::vector<Layers> runs;
        for (const auto &plan : {tiled(rows, Tile::M8), tiled(rows, Tile::M32),
                                 tiled(rows, Tile::M32, true),
                                 tiled(rows, Tile::M32, true, splash::ops::kMoeDownColumnTiles),
                                 MoE::plan(shape, rows, config)}) {
          local.seed(seed * 65536u + rows);
          runs.push_back(layers(plan, routing, 16));
        }
        std::array<std::vector<double>, 5> times;
        // Rotate order. Each plan occupies each slot equally often over five rounds.
        for (uint32_t r = 0; r < rounds + 2; ++r)
          for (size_t i = 0; i < runs.size(); ++i) {
            const size_t j = (r + i) % runs.size();
            const auto &run = runs[j];
            const double us = backend.submitCommandAsync(run.graph.dispatches()).wait().gpuSeconds *
                              1e6 / run.buffers.size();
            if (!(us > 0 && std::isfinite(us))) throw std::runtime_error("invalid GPU time");
            if (r >= 2) times[j].push_back(us);
          }
        const auto &ref = runs.front().buffers;
        uint64_t active = 0;
        uint64_t slots[3] = {};
        double norm = 0;
        double err[5] = {};
        for (size_t l = 0; l < ref.size(); ++l) {
          const auto *ids = static_cast<const uint32_t *>(ref[l].scratch.selectedExperts.contents());
          std::vector<uint32_t> counts(E);
          // Each row ends with the shared slice. Only routed experts need padding.
          const size_t stride = shape.routesPerToken();
          const auto *weights = static_cast<const float *>(ref[l].scratch.routingWeights.contents());
          printf("TRACE,{\"seed\":%u,\"rows\":%u,\"routing\":\"%s\",\"layer\":%zu,\"ids\":[",
                 seed, rows, routing == Routing::Random ? "random" : "pooled", l);
          for (size_t row = 0; row < rows; ++row) {
            printf("%s[", row ? "," : "");
            for (size_t k = 0; k < topK; ++k) {
              const auto id = ids[row * stride + k];
              ++counts.at(id);
              printf("%s%u", k ? "," : "", id);
            }
            printf("]");
            if (stride != topK + 1 || ids[row * stride + topK] != E)
              throw std::runtime_error("unexpected shared expert");
          }
          printf("],\"weights\":[");
          for (size_t row = 0; row < rows; ++row) {
            printf("%s[", row ? "," : "");
            for (size_t k = 0; k < topK; ++k)
              printf("%s%.9g", k ? "," : "", weights[row * stride + k]);
            printf("]");
          }
          printf("]}\n");
          for (auto count : counts) {
            active += count > 0;
            for (size_t b = 0; b < 3; ++b) {
              const uint32_t block = 16u << b;
              slots[b] += (count + block - 1) / block * block;
            }
          }
          const auto *y = static_cast<const __bf16 *>(ref[l].output.contents());
          for (size_t i = 0; i < rows * H; ++i) norm += double(y[i]) * double(y[i]);
          for (size_t j = 1; j < runs.size(); ++j) {
            const auto &buf = runs[j].buffers[l];
            if (std::memcmp(ids, buf.scratch.selectedExperts.contents(), rows * stride * sizeof(*ids)) ||
                std::memcmp(ref[l].input.contents(), buf.input.contents(), rows * H * sizeof(__bf16)))
              throw std::runtime_error("unpaired input or routing");
            const auto *z = static_cast<const __bf16 *>(buf.output.contents());
            for (size_t i = 0; i < rows * H; ++i) {
              const double d = double(z[i]) - double(y[i]);
              err[j] += d * d;
            }
          }
        }
        if (!(norm > 0 && std::isfinite(norm))) throw std::runtime_error("invalid reference");
        for (size_t j = 0; j < runs.size(); ++j) {
          const double rel = std::sqrt(err[j] / norm);
          if (!std::isfinite(rel)) throw std::runtime_error("nonfinite output");
          printf("PAIR,%u,%u,%s,%zu,%llu,%llu,%llu,%llu,%s,%s,%.8g", seed, rows,
                 routing == Routing::Random ? "random" : "pooled", ref.size(), active,
                 slots[0], slots[1], slots[2], stock, names[j], rel);
          for (double us : times[j]) printf(",%.3f", us);
          printf("\n");
        }
        fflush(stdout);
      }
  return 0;
}
