// The LOD and master reduction (pmp-library 3.0.0's decimation, MIT, changed in decimation_w.cpp) as one small program
// — built by setup/install.sh into runtime/bin; image_to_3d/mesh/reduce.py writes its inputs and reads its output.
// usage: pmp_reduce <in.bin> <out.bin> <faces> <imp.f32> <nref.f32> <angle_deg> <short_edge> <max_edge> <feature_deg>
//                   <aspect> <max_valence> <normal_dev_deg>
//   in.bin / out.bin   int64 nv, nf; float64 xyz × nv; int32 abc × nf
//   imp.f32            per vertex, the importance its removal's error is multiplied by
//   nref.f32           per vertex, the reference normal (3 floats) the grain limit reads
//   angle_deg          the grain limit's start; while the face count is not reached it is eased ×1.25 (to 80°, then off)
#include <pmp/surface_mesh.h>
#include <pmp/algorithms/features.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
namespace pmp {
void decimate_w(SurfaceMesh&, unsigned int, Scalar, Scalar, unsigned int, Scalar, Scalar, Scalar, Scalar);
void set_ncos(float, float);
void set_stopf(long long);
}
using namespace pmp;

template <class T> static bool read_floats(const char* p, std::vector<T>& out, size_t n) {
  FILE* g = std::fopen(p, "rb"); if (!g) return false;
  out.resize(n); size_t got = std::fread(out.data(), sizeof(T), n, g); std::fclose(g); return got == n;
}

int main(int argc, char** argv) {
  if (argc != 13) { std::fprintf(stderr, "usage: pmp_reduce <in.bin> <out.bin> <faces> <imp.f32> <nref.f32> <angle_deg> "
                                         "<short_edge> <max_edge> <feature_deg> <aspect> <max_valence> <normal_dev_deg>\n"); return 1; }
  FILE* f = std::fopen(argv[1], "rb"); if (!f) return 2;
  long long nv, nf; if (std::fread(&nv, 8, 1, f) != 1 || std::fread(&nf, 8, 1, f) != 1) return 2;
  std::vector<double> V(nv * 3); std::vector<int> F(nf * 3);
  if (std::fread(V.data(), 8, nv * 3, f) != (size_t)(nv * 3) || std::fread(F.data(), 4, nf * 3, f) != (size_t)(nf * 3)) return 2;
  std::fclose(f);
  std::vector<float> I, N;
  if (!read_floats(argv[4], I, nv) || !read_floats(argv[5], N, 3 * nv)) return 2;
  SurfaceMesh mesh; std::vector<Vertex> vh(nv);
  for (long long i = 0; i < nv; i++) vh[i] = mesh.add_vertex(Point(V[3*i], V[3*i+1], V[3*i+2]));
  long long skipped = 0;
  for (long long i = 0; i < nf; i++) { try { mesh.add_triangle(vh[F[3*i]], vh[F[3*i+1]], vh[F[3*i+2]]); } catch (...) { skipped++; } }
  auto imp = mesh.add_vertex_property<float>("v:imp", 1.0f);
  auto nr = mesh.add_vertex_property<Normal>("v:nref");
  for (long long i = 0; i < nv; i++) { imp[vh[i]] = I[i]; nr[vh[i]] = Normal(N[3*i], N[3*i+1], N[3*i+2]); }
  for (auto v : mesh.vertices()) if (mesh.is_isolated(v)) mesh.delete_vertex(v);
  mesh.garbage_collection();
  long long faces = std::atoll(argv[3]);
  double ang = std::atof(argv[6]), shortest = std::atof(argv[7]);
  size_t nfeat = std::atof(argv[9]) > 0 ? detect_features(mesh, std::atof(argv[9])) : 0;
  std::fprintf(stderr, "[pmp_reduce] in %zu vertices, %zu faces (%lld not manifold, skipped), %zu fold edges\n",
               mesh.n_vertices(), mesh.n_faces(), skipped, nfeat);
  auto t0 = std::chrono::steady_clock::now();
  set_stopf(faces);
  auto run = [&]() { decimate_w(mesh, 3, std::atof(argv[10]), std::atof(argv[8]), std::atoi(argv[11]), std::atof(argv[12]), 0.0, 1e-2, 1); };
  set_ncos(std::cos(ang * M_PI / 180.0), shortest); run();
  while ((long long)mesh.n_faces() > faces * 1.01 && ang < 80) {
    ang *= 1.25; set_ncos(std::cos(ang * M_PI / 180.0), shortest); run();
    std::fprintf(stderr, "[pmp_reduce] grain eased to %.1f deg: %zu faces\n", ang, mesh.n_faces());
  }
  if ((long long)mesh.n_faces() > faces * 1.01) { set_ncos(-2.0f, 0.0f); run(); ang = -1;
    std::fprintf(stderr, "[pmp_reduce] grain off: %zu faces\n", mesh.n_faces()); }
  mesh.garbage_collection();
  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::fprintf(stderr, "[pmp_reduce] out %zu vertices, %zu faces, grain %.1f deg (%.0f s)\n", mesh.n_vertices(), mesh.n_faces(), ang, sec);
  FILE* o = std::fopen(argv[2], "wb"); if (!o) return 3;
  long long ov = mesh.n_vertices(), of = mesh.n_faces(); std::fwrite(&ov, 8, 1, o); std::fwrite(&of, 8, 1, o);
  for (auto v : mesh.vertices()) { auto p = mesh.position(v); double d[3] = {p[0], p[1], p[2]}; std::fwrite(d, 8, 3, o); }
  for (auto fc : mesh.faces()) { int t[3]; int k = 0; for (auto v : mesh.vertices(fc)) t[k++] = v.idx(); std::fwrite(t, 4, 3, o); }
  std::fclose(o);
  return 0;
}
