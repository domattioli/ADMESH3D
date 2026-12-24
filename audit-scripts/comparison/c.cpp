#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Mesh_triangulation_3.h>
#include <CGAL/Mesh_complex_3_in_triangulation_3.h>
#include <CGAL/Mesh_criteria_3.h>
#include <CGAL/Labeled_mesh_domain_3.h>
#include <CGAL/make_mesh_3.h>
#include <CGAL/number_utils.h>
#include <chrono>
#include <fstream>
#include <map>
typedef CGAL::Exact_predicates_inexact_constructions_kernel K;
typedef K::FT FT; typedef K::Point_3 P;
typedef CGAL::Labeled_mesh_domain_3<K> D;
typedef CGAL::Mesh_triangulation_3<D>::type Tr; typedef CGAL::Mesh_complex_3_in_triangulation_3<Tr> C3; typedef CGAL::Mesh_criteria_3<Tr> Cr;
using namespace CGAL::parameters;
FT egg(const P&p){double x=p.x(),y=p.y()/.5,z=p.z()/.35;double k0=sqrt(x*x+y*y+z*z),X=x,Y=y/.5,Z=z/.35,k1=sqrt(X*X+Y*Y+Z*Z);return k1>1e-12?k0*(k0-1)/k1:-.35;}
FT dr(const P&p){double a=sqrt(p.x()*p.x()+p.y()*p.y()+p.z()*p.z())-1;double c=sqrt(p.x()*p.x()+p.y()*p.y())-.25;return std::max(a,-c);}
int main(int c,char**v){std::string s=v[1];double size=atof(v[2]),dist=atof(v[3]);
 D d=D::create_implicit_mesh_domain(function= s=="egg"?egg:dr, bounding_object=K::Sphere_3(s=="egg"?P(0,0,0):P(.6,0,0),s=="egg"?2.:4.), relative_error_bound=1e-6);
 Cr cr(facet_angle=30,facet_size=size,facet_distance=dist,cell_radius_edge_ratio=2,cell_size=size);
 auto t=std::chrono::steady_clock::now(); C3 m=CGAL::make_mesh_3<C3>(d,cr,perturb(),exude());
 double el=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
 std::ofstream f(v[4]);f.precision(17);f<<el<<"\n";std::map<Tr::Vertex_handle,int> id;
 for(auto it=m.cells_in_complex_begin();it!=m.cells_in_complex_end();++it){f<<"t";for(int i=0;i<4;i++){auto q=it->vertex(i)->point();f<<" "<<q.x()<<" "<<q.y()<<" "<<q.z();}f<<"\n";}}
