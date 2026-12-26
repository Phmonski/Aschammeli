#ifndef MIDGARD_BUDGETS_H
#define MIDGARD_BUDGETS_H
#include "Midgard.H"
#include "ERF_DataStruct.H"
#include <AMReX_MultiFab.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParallelDescriptor.H>
#include <iomanip>

namespace midgard {
inline void update_outlet_mass_feedback(double time, const amrex::MultiFab& state,
                                       const amrex::MultiFab& jacobian,
                                       const amrex::Geometry& geom) {
    const auto& s=settings();
    if (!s.parent_mass_feedback) return;
    double mass=0;
    for (amrex::MFIter mfi(state); mfi.isValid(); ++mfi) {
        const auto box=mfi.validbox();
        const auto rho=state.const_array(mfi), detJ=jacobian.const_array(mfi);
        for (int k=box.smallEnd(2); k<=box.bigEnd(2); ++k)
          for (int j=box.smallEnd(1); j<=box.bigEnd(1); ++j)
            for (int i=box.smallEnd(0); i<=box.bigEnd(0); ++i)
                mass+=rho(i,j,k,Rho_comp)*detJ(i,j,k);
    }
    const auto dx=geom.CellSizeArray();
    mass*=dx[0]*dx[1]*dx[2];
    amrex::ParallelDescriptor::ReduceRealSum(mass);
    if (!std::isfinite(mass) || mass<=0) amrex::Abort("Invalid child mass for outlet pressure feedback");
    const auto& outlet=s.outlet;
    const auto [frame,weight]=outlet.interval(time);
    const double ratio=(1-weight)*outlet.mass_ratios[frame]+weight*outlet.mass_ratios[frame+1];
    // Scale only the imposed outlet pressure. Continuity changes the child
    // mass through the resulting face fluxes.
    outlet_pressure_multiplier()=std::pow(outlet.initial_mass_kg*ratio/mass,s.parent_mass_feedback_gain);
}

// ERF's final-stage avg_*mom includes terrain face metrics and the acoustic
// substep average used in continuity. Integrating this flux measures mass
// exchange independently of a change in domain-integrated mass.
inline void mass_export(double time, double dt, const amrex::MultiFab& mx,
                        const amrex::MultiFab& my, const amrex::Geometry& geom) {
    if(!settings().enabled) return;
    double exported=0;
    auto domain=geom.Domain(); auto dx=geom.CellSizeArray();
    for(int d=0;d<2;++d) {
        if(geom.isPeriodic(d)) continue;
        const auto& flux=d==0 ? mx:my;
        for(amrex::MFIter mfi(flux);mfi.isValid();++mfi) {
            auto a=flux.const_array(mfi); auto b=mfi.validbox();
            for(int side=0;side<2;++side) {
                int face=side ? domain.bigEnd(d)+1:domain.smallEnd(d);
                if(face<b.smallEnd(d) || face>b.bigEnd(d)) continue;
                for(int k=b.smallEnd(2);k<=b.bigEnd(2);++k)
                  for(int o=b.smallEnd(1-d);o<=b.bigEnd(1-d);++o)
                    exported+=(side ? 1:-1)*a(d==0 ? face:o,d==1 ? face:o,k)*dx[1-d]*dx[2]*dt;
            }
        }
    }
    amrex::ParallelDescriptor::ReduceRealSum(exported);
    if(amrex::ParallelDescriptor::IOProcessor()) {
        bool first=time<=dt+1.e-7;
        std::ofstream out("mass_fluxes.csv",first ? std::ios::out:std::ios::app);
        if(first) out << "end_seconds,dt_seconds,dry_mass_export_kg\n";
        out << std::setprecision(17) << time << ',' << dt << ',' << exported << '\n';
        if(!out) amrex::Abort("Cannot write Midgard continuity budget");
    }
}
// Diagnostic reconstruction at native boundary faces, sampled every dynamical
// step. This does not modify the state or claim access to the RK-integrated flux.
inline void boundary_budget(double time, const amrex::MultiFab& state,
                            const amrex::MultiFab& u, const amrex::MultiFab& v,
                            const amrex::MultiFab& w, const amrex::MultiFab& z,
                            const amrex::MultiFab& ax, const amrex::MultiFab& ay,
                            const amrex::Geometry& geom,
                            const MoistureComponentIndices& moisture) {
    if(!settings().enabled) return;
    double rates[3]={0,0,0};
    const auto domain=geom.Domain(); const auto dx=geom.CellSizeArray();
    const std::array<int,6> species{moisture.qv,moisture.qc,moisture.qi,moisture.qr,moisture.qs,moisture.qg};
    for(amrex::MFIter mfi(state);mfi.isValid();++mfi) {
        const auto box=mfi.validbox();
        const auto s=state.const_array(mfi), uu=u.const_array(mfi), vv=v.const_array(mfi);
        const auto ww=w.const_array(mfi), zz=z.const_array(mfi);
        const auto axx=ax.const_array(mfi), ayy=ay.const_array(mfi);
        auto contents=[&](int i,int j,int k) {
            double rho=s(i,j,k,Rho_comp),rt=s(i,j,k,RhoTheta_comp);
            double q[6]={};
            double qt=0;
            for(std::size_t n=0;n<species.size();++n) {
                if(species[n]>=0) q[n]=s(i,j,k,species[n])/rho;
                qt+=q[n];
            }
            double t=getTgivenRandRTh(rho,rt,q[0]);
            // Velocity outside the domain uses the adjacent interior column;
            // this term is a small diagnostic approximation to face enthalpy.
            int ii=std::clamp(i,domain.smallEnd(0),domain.bigEnd(0));
            int jj=std::clamp(j,domain.smallEnd(1),domain.bigEnd(1));
            double uc=.5*(uu(ii,jj,k)+uu(ii+1,jj,k));
            double vc=.5*(vv(ii,jj,k)+vv(ii,jj+1,k));
            double wc=.5*(ww(ii,jj,k)+ww(ii,jj,k+1));
            double specific=717.5*t+q[0]*(1410*(t-273.15)+2.5e6)
                +(q[1]+q[3])*4186*(t-273.15)+(q[2]+q[4]+q[5])*(2106*(t-273.15)-3.34e5)
                +(1+qt)*(9.81*zz(i,j,k)+.5*(uc*uc+vc*vc+wc*wc));
            return std::array<double,3>{rho,rho*qt,rho*specific+getPgivenRTh(rt,q[0])};
        };
        for(int direction=0;direction<2;++direction) {
            if(geom.isPeriodic(direction)) continue;
            for(int side=0;side<2;++side) {
                int face=side ? domain.bigEnd(direction)+1:domain.smallEnd(direction);
                if((side ? box.bigEnd(direction)+1:box.smallEnd(direction))!=face) continue;
                const int other=1-direction;
                for(int k=box.smallEnd(2);k<=box.bigEnd(2);++k)
                  for(int a=box.smallEnd(other);a<=box.bigEnd(other);++a) {
                    int i=direction==0 ? face:a, j=direction==1 ? face:a;
                    auto left=contents(i-(direction==0),j-(direction==1),k);
                    auto right=contents(i,j,k);
                    double speed=direction==0 ? uu(i,j,k):vv(i,j,k);
                    double area=(direction==0 ? axx(i,j,k)*dx[1]:ayy(i,j,k)*dx[0])*dx[2];
                    for(int n=0;n<3;++n) rates[n]+=(side ? 1:-1)*speed*area*.5*(left[n]+right[n]);
                  }
            }
        }
    }
    amrex::ParallelDescriptor::ReduceRealSum(rates,3);
    if(amrex::ParallelDescriptor::IOProcessor()) {
        std::ofstream out("boundary_fluxes.csv",time==0 ? std::ios::out:std::ios::app);
        if(time==0) out << "seconds,dry_mass_out_kg_s,water_out_kg_s,energy_out_W\n";
        out << std::setprecision(17) << time;
        for(double value:rates) out << ',' << value;
        out << '\n';
        if(!out) amrex::Abort("Cannot write Midgard boundary budgets");
    }
}
}
#endif
