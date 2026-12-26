#ifndef MIDGARD_ADAPTER_H
#define MIDGARD_ADAPTER_H
// CPU-only problem adapter. Core ERF equations and microphysics remain upstream.
#include <AMReX_ParmParse.H>
#include <AMReX_Box.H>
#include <AMReX_Array4.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_MFIter.H>
#include <fstream>
#include <vector>
#include <array>
#include <cmath>
#include <algorithm>
#include <utility>
#include "ERF_EOS.H"
#include "ERF_IndexDefines.H"
#include "ERF_TerrainMetrics.H"

namespace midgard {
struct ParentOutlet {
    int cells=0, levels=0;
    double initial_mass_kg=0;
    std::vector<double> times, mass_ratios, exner_anomalies;

    std::size_t offset(std::size_t frame, int face, int column, int k) const {
        return ((frame*2 + face)*cells + column)*levels + k;
    }

    std::pair<std::size_t,double> interval(double time) const {
        auto next=std::upper_bound(times.begin(),times.end(),time);
        auto index=std::clamp<std::size_t>(next-times.begin(),1,times.size()-1)-1;
        return {index, std::clamp((time-times[index])/(times[index+1]-times[index]),0.0,1.0)};
    }
};

struct SurfaceGrid {
    int cells=0;
    std::vector<std::array<double,5>> columns;

    explicit SurfaceGrid(const std::string& path) {
        std::ifstream input(path);
        input >> cells;
        if (!input || cells<8) amrex::Abort("Invalid Midgard surface file");
        columns.resize(static_cast<std::size_t>(cells)*cells);
        for (auto& row:columns) for (auto& v:row) input >> v;
        if (!input) amrex::Abort("Truncated Midgard surface file");
    }
};

struct Settings {
    bool enabled=false, forcing=true, sounding_boundary=true, parent_mass_feedback=false;
    std::array<bool,4> replayed_faces{}; // west, east, south, north
    ParentOutlet outlet;
    double parent_mass_feedback_gain=1;
    double map_x0=0, map_y0=0, map_dx=0, phase=0, start=6, year=365;
    double orbit=50, patch=85, mean_y=5, shift=80, tilt=23.5, edge=.2;
    double land_heat=2, water_heat=.12, land_tau=24, water_tau=240;
    double portal_strength=1, portal_temp=-35, portal_tau=12;
    std::vector<SurfaceGrid> surfaces;
    std::vector<std::array<double,5>> profile;
    std::vector<double> exner;
    Settings() {
        amrex::ParmParse pp("midgard");
        pp.query("enabled",enabled);
        if (!enabled) return;
        pp.query("forcing",forcing);
        pp.query("sounding_boundary",sounding_boundary);
        std::vector<int> replayed;
        if (pp.queryarr("replayed_faces", replayed)) {
            AMREX_ALWAYS_ASSERT(replayed.size() == replayed_faces.size());
            for (std::size_t n = 0; n < replayed.size(); ++n) {
                replayed_faces[n] = replayed[n] != 0;
            }
        }
        pp.get("map_x0",map_x0); pp.get("map_y0",map_y0); pp.get("map_dx",map_dx);
        pp.get("phase",phase); pp.get("start",start); pp.get("year",year);
        pp.get("orbit",orbit); pp.get("patch",patch); pp.get("mean_y",mean_y);
        pp.get("shift",shift); pp.get("tilt",tilt); pp.get("edge",edge);
        pp.get("land_heat",land_heat); pp.get("water_heat",water_heat);
        pp.get("land_tau",land_tau); pp.get("water_tau",water_tau);
        pp.get("portal_strength",portal_strength); pp.get("portal_temp",portal_temp);
        pp.get("portal_tau",portal_tau);
        std::string filename; pp.get("surface_file",filename);
        surfaces.emplace_back(filename);
        std::vector<std::string> refined_files;
        pp.queryarr("refined_surface_files", refined_files);
        for (const auto& file:refined_files) surfaces.emplace_back(file);
        std::string sounding_file; pp.get("sounding_file",sounding_file);
        std::ifstream sounding(sounding_file);
        std::string header; std::getline(sounding,header);
        std::array<double,5> row;
        while(sounding >> row[0] >> row[1] >> row[2] >> row[3] >> row[4]) profile.push_back(row);
        if(profile.size()<2) amrex::Abort("Invalid Midgard sounding");
        // Hydrostatic pressure of the external sounding reservoir. Integrating
        // Exner pressure avoids a pressure/temperature iteration at each ghost cell.
        exner.resize(profile.size()); exner[0]=std::pow(101325.0/100000.0,287.0/1004.5);
        auto slope=[](const auto& a) {
            double q=a[2]*.001;
            return -9.81/(1004.5*a[1])*(1+q)/(1+q/.622);
        };
        for(std::size_t k=1;k<profile.size();++k)
            exner[k]=exner[k-1]+.5*(slope(profile[k])+slope(profile[k-1]))*(profile[k][0]-profile[k-1][0]);

        pp.query("parent_mass_feedback", parent_mass_feedback);
        pp.query("parent_mass_feedback_gain", parent_mass_feedback_gain);
        if (!std::isfinite(parent_mass_feedback_gain) || parent_mass_feedback_gain<=0) {
            amrex::Abort("Parent mass feedback gain must be finite and positive");
        }
        std::string outlet_file;
        if (pp.query("parent_outlet_file", outlet_file)) {
            if (!sounding_boundary || replayed_faces != std::array<bool,4>{true,false,true,false}) {
                amrex::Abort("Parent outlet pressure requires replay on west and south");
            }
            std::ifstream input(outlet_file);
            int frames=0;
            input >> outlet.cells >> outlet.levels >> frames >> outlet.initial_mass_kg;
            if (!input || outlet.cells != surfaces.front().cells || outlet.levels < 1 || frames < 2 ||
                !std::isfinite(outlet.initial_mass_kg) || outlet.initial_mass_kg <= 0) {
                amrex::Abort("Invalid parent outlet header");
            }
            for (int frame=0; frame<frames; ++frame) {
                double time=0, mass_ratio=0;
                input >> time >> mass_ratio;
                if (!input || !std::isfinite(time) || !std::isfinite(mass_ratio) || mass_ratio <= 0 ||
                    (frame ? time <= outlet.times.back() : time != 0)) {
                    amrex::Abort("Invalid parent outlet timestamp or mass ratio");
                }
                outlet.times.push_back(time);
                outlet.mass_ratios.push_back(mass_ratio);
                for (int i=0; i<2*outlet.cells*outlet.levels; ++i) {
                    double height=0, pressure_pa=0;
                    input >> height >> pressure_pa;
                    if (!input || !std::isfinite(height) || !std::isfinite(pressure_pa) || pressure_pa <= 0) {
                        amrex::Abort("Invalid parent outlet height or pressure");
                    }
                    outlet.exner_anomalies.push_back(std::pow(pressure_pa/100000,287.0/1004.5)-base_exner(height));
                }
            }
        } else if (parent_mass_feedback) {
            amrex::Abort("Parent mass feedback requires an outlet pressure series");
        }
    }
    const SurfaceGrid& surface_grid(int level) const {
        if (static_cast<std::size_t>(level) >= surfaces.size()) {
            amrex::Abort("Midgard needs a surface file for every refined level");
        }
        return surfaces[level];
    }
    double light(double x,double y,double clock,double season) const {
        constexpr double pi=3.14159265358979323846;
        double b=tilt*pi/180*std::sin(season), a=2*pi*(clock/24-.25);
        double sx=orbit*std::cos(a), sy=mean_y+shift*std::sin(season)-orbit*std::sin(b)*std::sin(a);
        double altitude=(std::sin(b)+std::cos(b)*std::sin(a))/(std::cos(b)+std::abs(std::sin(b)));
        if (altitude<=1e-12) return 0;
        double q=std::clamp((patch-std::hypot(x-sx,y-sy))/(patch*edge),0.0,1.0);
        return q*q*(3-2*q)*altitude;
    }
    std::array<double,5> at(double z) const {
        auto hi=std::upper_bound(profile.begin(),profile.end(),z,[](double a,const auto& b){return a<b[0];});
        if(hi==profile.begin()) return profile.front();
        if(hi==profile.end()) return profile.back();
        auto lo=hi-1; double f=(z-(*lo)[0])/((*hi)[0]-(*lo)[0]);
        std::array<double,5> result;
        for(int n=0;n<5;++n) result[n]=(*lo)[n]*(1-f)+(*hi)[n]*f;
        return result;
    }
    double base_exner(double z) const {
        auto hi=std::upper_bound(profile.begin(),profile.end(),z,[](double a,const auto& b){return a<b[0];});
        std::size_t k=std::clamp<std::size_t>(hi-profile.begin(),1,profile.size()-1);
        double f=(z-profile[k-1][0])/(profile[k][0]-profile[k-1][0]);
        return exner[k-1]*(1-f)+exner[k]*f;
    }
};
inline const Settings& settings() { static Settings s; return s; }
inline double& outlet_pressure_multiplier() { static double ratio=1; return ratio; }

inline void land_mask(amrex::iMultiFab& mask, int level, const amrex::Box& domain) {
    const auto& s=settings(); if(!s.enabled) return;
    const auto& surface=s.surface_grid(level);
    const int n=surface.cells;
    if (domain.length(0)!=n || domain.length(1)!=n) {
        amrex::Abort("Midgard surface file must cover the full level domain");
    }
    for(amrex::MFIter mfi(mask);mfi.isValid();++mfi) {
        auto a=mask.array(mfi); auto box=mfi.fabbox();
        for(int k=box.smallEnd(2);k<=box.bigEnd(2);++k)
          for(int j=box.smallEnd(1);j<=box.bigEnd(1);++j)
            for(int i=box.smallEnd(0);i<=box.bigEnd(0);++i)
              a(i,j,k)=surface.columns[std::clamp(j,0,n-1)*n+std::clamp(i,0,n-1)][1]<.5 ? 1:0;
    }
}

// Supply inflowing scalars from the sounding. Outgoing scalars use native
// extrapolation. Hydrostatic external pressure closes the acoustic boundary;
// all-Neumann pressure otherwise leaves the domain's mean pressure unanchored.
inline void boundary(const amrex::Box& box, const amrex::Box& domain,
                     const amrex::Array4<amrex::Real>& dest,
                     const amrex::Array4<const amrex::Real>& u,
                     const amrex::Array4<const amrex::Real>& v,
                     const amrex::Array4<const amrex::Real>& z,
                     int component, int first=0, int count=1, double time=0) {
    const auto& s=settings(); if(!s.enabled || !s.sounding_boundary) return;
    const int nx=domain.bigEnd(0),ny=domain.bigEnd(1);
    const bool use_parent=component<0 && !s.outlet.times.empty();
    if (use_parent && s.outlet.levels != domain.length(2)) amrex::Abort("Parent outlet vertical grid differs from child");
    const auto [frame,weight]=use_parent ? s.outlet.interval(time) : std::pair<std::size_t,double>{0,0};
    auto anomaly=[&](int face,int column,int k) {
        auto lower=s.outlet.offset(frame,face,column,k);
        auto upper=s.outlet.offset(frame+1,face,column,k);
        return (1-weight)*s.outlet.exner_anomalies[lower]+weight*s.outlet.exner_anomalies[upper];
    };
    const double multiplier=use_parent ? outlet_pressure_multiplier() : 1;
    for(int k=box.smallEnd(2);k<=box.bigEnd(2);++k)
      for(int j=box.smallEnd(1);j<=box.bigEnd(1);++j)
        for(int i=box.smallEnd(0);i<=box.bigEnd(0);++i) {
            // Leave externally driven faces, including their corners, to ERF.
            if ((s.replayed_faces[0] && (i < 0 || (component == 0 && i == 0))) ||
                (s.replayed_faces[1] && i > nx) ||
                (s.replayed_faces[2] && (j < 0 || (component == 1 && j == 0))) ||
                (s.replayed_faces[3] && j > ny)) continue;
            int ii=std::clamp(i,0,nx),jj=std::clamp(j,0,ny);
            bool incoming=(i<0 && u(0,jj,k)>0)||(i>nx+(component==0) && u(nx+1,jj,k)<0)
                       ||(j<0 && v(ii,0,k)>0)||(j>ny+(component==1) && v(ii,ny+1,k)<0);
            if(component==0) incoming=incoming||(i==0 && u(0,jj,k)>0)||(i==nx+1 && u(nx+1,jj,k)<0);
            if(component==1) incoming=incoming||(j==0 && v(ii,0,k)>0)||(j==ny+1 && v(ii,ny+1,k)<0);
            if(component>=0) {
                if(incoming) dest(i,j,k)=s.at(Compute_Z_AtCellCenter(ii,jj,k,z))[3+component];
                continue;
            }
            if(i>=0 && i<=nx && j>=0 && j<=ny) continue;
            double height=Compute_Z_AtCellCenter(i,j,k,z);
            auto a=s.at(height);
            double rho=dest(i,j,k,Rho_comp),rt=dest(i,j,k,RhoTheta_comp);
            double qold=dest(i,j,k,RhoQ1_comp)/rho, qnew=incoming ? a[2]*.001:qold;
            double theta=incoming ? a[1]:rt/rho;
            double target_exner=s.base_exner(height);
            if (use_parent) {
                // Carry the pressure anomaly to the child's ghost height, including
                // the corner shared by the two outlets.
                double delta=(i>nx ? anomaly(0,jj,k) : 0)+(j>ny ? anomaly(1,ii,k) : 0);
                target_exner+=delta/((i>nx)+(j>ny));
            }
            double pressure_pa=100000*std::pow(target_exner,1004.5/287.0)*multiplier;
            double newrt=getRhoThetagivenP(pressure_pa,qnew), newrho=newrt/theta;
            for(int n=first;n<first+count;++n) {
                if(n==Rho_comp) dest(i,j,k,n)=newrho;
                else if(n==RhoTheta_comp) dest(i,j,k,n)=newrt;
                else if(n==RhoQ1_comp) dest(i,j,k,n)=newrho*qnew;
                else if(n>=RhoQ1_comp) dest(i,j,k,n)=incoming ? 0:dest(i,j,k,n)*newrho/rho;
            }
        }
}

inline void sources(const amrex::Box& box, const amrex::Array4<const amrex::Real>& state,
                    const amrex::Array4<const amrex::Real>& z,
                    const amrex::Array4<amrex::Real>& src, double seconds, int level) {
    const auto& s=settings();
    if (!s.enabled || !s.forcing) return;
    const auto& surface=s.surface_grid(level);
    const int n=surface.cells;
    const double map_dx=s.map_dx*(static_cast<double>(s.surfaces.front().cells)/n);
    const double hour=seconds/3600, phase=s.phase+2*3.14159265358979323846*hour/(24*s.year);
    // Calculated per column rather than per cell; includes the moving daily reference.
    for(int j=box.smallEnd(1); j<=box.bigEnd(1); ++j)
      for(int i=box.smallEnd(0); i<=box.bigEnd(0); ++i) {
        const auto& a=surface.columns.at(j*n+i);
        double x=s.map_x0+(i+.5)*map_dx, y=s.map_y0+(j+.5)*map_dx;
        double ref=0; for(int t=0;t<48;++t) ref+=s.light(x,y,(t+.5)*.5,phase)/48;
        double light=s.light(x,y,hour+s.start,phase), water=a[1];
        double target=a[2]+a[3]*std::sin(phase);
        target=(1-water)*target+water*std::max(target,-1.8)-.006*a[0];
        double heat=(1-water)*s.land_heat+water*s.water_heat;
        double tau=(1-water)*s.land_tau+water*s.water_tau;
        for(int k=box.smallEnd(2); k<=box.bigEnd(2); ++k) {
            double rho=state(i,j,k,Rho_comp), rt=state(i,j,k,RhoTheta_comp);
            double qv=state(i,j,k,RhoQ1_comp)/rho;
            double temp=getTgivenRandRTh(rho,rt,qv)-273.15;
            double portal=-s.portal_strength*a[4]*std::max(temp-s.portal_temp,0.0)/s.portal_tau;
            double rate=(heat*(light-ref)+(target-temp)/tau+portal)*std::exp(-std::max(z(i,j,k)-a[0],0.0)/1000)/3600;
            // d(theta)/dT at fixed Exner pressure; a prescribed thermal source.
            src(i,j,k,RhoTheta_comp)+=rt/(temp+273.15)*rate;
        }
      }
}
}
#endif
