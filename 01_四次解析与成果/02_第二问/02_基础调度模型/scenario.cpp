// Scenario replay and reverse sensitivity. Energy is measured above the 1200 kWh safety floor.
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif
static constexpr double maxFlow=5000./6, cap=9600., eta=.9;
EXPORT double replay(int H, int K, double start, double value, double penalty, const double* net,
 const double* price, const double* q, double* gradient) {
    double obj=0., dx[144]; int kind[144];
    if (H<1 || H>144 || K<1) return 1e60;
    for(int t=0;t<H;t++) gradient[t]=0.;
    for(int k=0;k<K;k++){
        double y=start;
        for(int t=0;t<H;t++){
            int i=k*H+t; double v=q[t]-net[i];
            if(v>=0){
                const double u=v>maxFlow?maxFlow:v;
                if(y+eta*u>=cap){ kind[t]=0; y=cap; }
                else { y+=eta*u; kind[t]=1; dx[t]=v<maxFlow?eta:0.; }
            }else{
                double w=-v;
                if(y*eta<=maxFlow && y*eta<=w){
                    obj+=5*price[i]*(w-y*eta); y=0; kind[t]=2;
                }else if (w>=maxFlow){
                    obj+=5*price[i]*(w-maxFlow); y-=maxFlow/eta; kind[t]=3;
                }else{ y-=w/eta; kind[t]=1; dx[t]=1/eta; }
            }
        }
        double delta=y-4800.;
        obj+=-value*delta+penalty*delta*delta/9600.;
        double slope=-value+penalty*delta/4800.;
        for(int t=H-1;t>=0;t--){
            int i=k*H+t;
            if(kind[t]==0)slope=0.;
            else if(kind[t]==1)gradient[t]+=dx[t]*slope;
            else {gradient[t]-=5*price[i]; if(kind[t]==2)slope=-5*price[i]*eta;}
        }
    }
    for(int t=0;t<H;t++) gradient[t]/=K;
    return obj/K;
}
