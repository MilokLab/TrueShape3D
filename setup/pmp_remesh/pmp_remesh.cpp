// Adaptive remeshing of a triangle mesh with pmp-library (MIT): Botsch & Kobbelt 2004 with the curvature-adaptive
// edge length of Dunyach et al. 2013; folds over an angle kept as feature lines.
// usage: pmp_remesh <in.bin> <out.bin> <min_edge> <max_edge> <approx_error> <feature_deg> [iterations=10]
// .bin: int64 nV, int64 nF, float64 V[nV*3], int32 F[nF*3]
#include <pmp/surface_mesh.h>
#include <pmp/algorithms/remeshing.h>
#include <pmp/algorithms/features.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <chrono>
using namespace pmp;
int main(int argc, char** argv) {
  if (argc < 7) { std::fprintf(stderr, "usage\n"); return 1; }
  FILE* f = std::fopen(argv[1], "rb"); if (!f) return 2;
  long long nv, nf; std::fread(&nv, 8, 1, f); std::fread(&nf, 8, 1, f);
  std::vector<double> V(nv * 3); std::vector<int> F(nf * 3);
  std::fread(V.data(), 8, nv * 3, f); std::fread(F.data(), 4, nf * 3, f); std::fclose(f);
  SurfaceMesh mesh; std::vector<Vertex> vh(nv);
  for (long long i = 0; i < nv; i++) vh[i] = mesh.add_vertex(Point(V[3*i], V[3*i+1], V[3*i+2]));
  long long skipped = 0;
  for (long long i = 0; i < nf; i++) {
    try { mesh.add_triangle(vh[F[3*i]], vh[F[3*i+1]], vh[F[3*i+2]]); } catch (...) { skipped++; }
  }
  for (auto v : mesh.vertices()) if (mesh.is_isolated(v)) mesh.delete_vertex(v);
  mesh.garbage_collection();
  std::fprintf(stderr, "[pmp_remesh] in %lld vertices, %lld faces, %lld faces skipped (non-manifold)\n", nv, nf, skipped);
  auto t0 = std::chrono::steady_clock::now();
  size_t nfeat = detect_features(mesh, std::atof(argv[6]));
  unsigned it = argc > 7 ? std::atoi(argv[7]) : 10;
  adaptive_remeshing(mesh, std::atof(argv[3]), std::atof(argv[4]), std::atof(argv[5]), it, true);
  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  mesh.garbage_collection();
  std::fprintf(stderr, "[pmp_remesh] %zu feature edges; out %zu vertices, %zu faces (%.0f s)\n", nfeat, mesh.n_vertices(), mesh.n_faces(), sec);
  FILE* o = std::fopen(argv[2], "wb"); if (!o) return 3;
  long long ov = mesh.n_vertices(), of = mesh.n_faces(); std::fwrite(&ov, 8, 1, o); std::fwrite(&of, 8, 1, o);
  for (auto v : mesh.vertices()) { auto p = mesh.position(v); double d[3] = {p[0], p[1], p[2]}; std::fwrite(d, 8, 3, o); }
  for (auto fc : mesh.faces()) { int t[3]; int k = 0; for (auto v : mesh.vertices(fc)) t[k++] = v.idx(); std::fwrite(t, 4, 3, o); }
  std::fclose(o);
  return 0;
}
