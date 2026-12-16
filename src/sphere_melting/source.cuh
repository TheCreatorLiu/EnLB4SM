    // Apply after the complete source. Keep its zeroth moment even when a
    // negative heat source would exhaust one nearly empty kinetic direction.
    if(heat && mass+source>0. && isfinite(mass+source)){
        double contraction=1.;
        bool depleted=false;
        for(int i=0;i<7;i++) if(post[i]<=0.){
            depleted=true;
            const double ref=(mass+source)*w7(i);
            contraction=fmin(contraction,ref/(ref-post[i]));
        }
        if(depleted){
            contraction*=1.-0x1p-20;
            for(int i=1;i<7;i++){
                const double ref=(mass+source)*w7(i);
                post[i]=ref+contraction*(post[i]-ref);
            }
            post[0]=mass+source-moving7(post);
        }
    }
