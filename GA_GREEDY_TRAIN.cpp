#include <iostream>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <numeric>
#include <chrono>
#include <climits>

using namespace std;

const int ROWS = 10;
const int COLS = 17;
const int TARGET = 10;
mt19937 rng(chrono::steady_clock::now().time_since_epoch().count());

struct Params {
    float w_cells;
    float w_steal;
    float w_risk;

    static Params random(){
        uniform_real_distribution<float> d(0.0f, 5.0f);
        return {d(rng), d(rng), d(rng)};
    }
    Params crossover(const Params& o) const {
        uniform_real_distribution<float> d(0.0f,1.0f);
        float t=d(rng);
        return {w_cells*(1-t)+o.w_cells*t,
                w_steal*(1-t)+o.w_steal*t,
                w_risk *(1-t)+o.w_risk *t};
    }
    void mutate(float rate){
        normal_distribution<float> d(0.0f,0.5f);
        uniform_real_distribution<float> u(0.0f,1.0f);
        if(u(rng)<rate) w_cells=max(0.01f,w_cells+d(rng));
        if(u(rng)<rate) w_steal=max(0.0f, w_steal+d(rng));
        if(u(rng)<rate) w_risk =max(0.0f, w_risk +d(rng));
    }
    void print() const {
        printf("w_cells=%.4f w_steal=%.4f w_risk=%.4f",w_cells,w_steal,w_risk);
    }
};

struct Move { int r1,c1,r2,c2; };

struct State {
    int board[ROWS][COLS];
    int ownership[ROWS][COLS];
    int prefix[ROWS+1][COLS+1];
    int scores[2];
    int passes;

    void build_prefix(){
        memset(prefix,0,sizeof(prefix));
        for(int r=0;r<ROWS;r++)
            for(int c=0;c<COLS;c++)
                prefix[r+1][c+1]=board[r][c]
                    +prefix[r][c+1]+prefix[r+1][c]-prefix[r][c];
    }
    int rect_sum(int r1,int c1,int r2,int c2) const {
        return prefix[r2+1][c2+1]-prefix[r1][c2+1]
              -prefix[r2+1][c1]+prefix[r1][c1];
    }
    bool check_edges(int r1,int c1,int r2,int c2) const {
        bool rf=false,rb=false,cf=false,cb=false;
        for(int r=r1;r<=r2;r++)
            for(int c=c1;c<=c2;c++)
                if(board[r][c]!=0){
                    if(r==r1)rf=true; if(r==r2)rb=true;
                    if(c==c1)cf=true; if(c==c2)cb=true;
                }
        return rf&&rb&&cf&&cb;
    }
    int get_moves(Move* out) const {
        int cnt=0;
        for(int r1=0;r1<ROWS;r1++)
        for(int r2=r1;r2<ROWS;r2++){
            int c1=0;
            for(int c2=0;c2<COLS;c2++){
                int s=rect_sum(r1,c1,r2,c2);
                while(s>TARGET&&c1<c2){c1++;s=rect_sum(r1,c1,r2,c2);}
                if(s==TARGET&&c1<=c2&&check_edges(r1,c1,r2,c2))
                    out[cnt++]={r1,c1,r2,c2};
            }
        }
        return cnt;
    }
    void apply(int r1,int c1,int r2,int c2,int player){
        for(int r=r1;r<=r2;r++)
            for(int c=c1;c<=c2;c++){
                int prev=ownership[r][c];
                if(prev!=0&&prev!=player) scores[prev-1]--;
                ownership[r][c]=player;
                board[r][c]=0;
            }
        scores[player-1]+=(r2-r1+1)*(c2-c1+1);
        build_prefix();
    }
    bool is_terminal() const { return passes>=2; }
};

State make_random_board(){
    State s;
    memset(s.ownership,0,sizeof(s.ownership));
    s.scores[0]=s.scores[1]=0; s.passes=0;
    uniform_int_distribution<int> d(1,9);
    for(int r=0;r<ROWS;r++)
        for(int c=0;c<COLS;c++)
            s.board[r][c]=d(rng);
    s.build_prefix();
    return s;
}

// 2수 lookahead로 최선 수 선택
// 내 수 → 상대 최선(칸+뺏기) → 내 순이득 합산
Move pick_move(const State& s, int player, const Params& p){
    int opp=3-player;
    Move moves[500];
    int n=s.get_moves(moves);
    if(n==0) return {-1,-1,-1,-1};

    float best=-1e9f;
    int bi=0;
    for(int i=0;i<n;i++){
        int cells=(moves[i].r2-moves[i].r1+1)*(moves[i].c2-moves[i].c1+1);

        // 내 수 적용
        State s1=s;
        s1.apply(moves[i].r1,moves[i].c1,moves[i].r2,moves[i].c2,player);

        // 상대 최선: 칸+뺏기 최대
        Move om[500]; int on=s1.get_moves(om);
        int best_opp=-1, opp_steal=0;
        Move opp_m={-1,-1,-1,-1};
        for(int j=0;j<on;j++){
            int ocells=(om[j].r2-om[j].r1+1)*(om[j].c2-om[j].c1+1);
            int osteal=0;
            for(int r=om[j].r1;r<=om[j].r2;r++)
                for(int c=om[j].c1;c<=om[j].c2;c++)
                    if(s1.ownership[r][c]==player) osteal++;
            if(ocells+osteal>best_opp){best_opp=ocells+osteal;opp_steal=osteal;opp_m=om[j];}
        }

        // 상대 수 적용
        State s2=s1;
        if(opp_m.r1>=0)
            s2.apply(opp_m.r1,opp_m.c1,opp_m.r2,opp_m.c2,opp);

        // 내 다음 수 최선 순이득
        Move mm[500]; int mn=s2.get_moves(mm);
        int best_next_risk=0, best_next_cells=0;
        for(int j=0;j<mn;j++){
            int nc=(mm[j].r2-mm[j].r1+1)*(mm[j].c2-mm[j].c1+1);
            State tmp=s2;
            tmp.apply(mm[j].r1,mm[j].c1,mm[j].r2,mm[j].c2,player);
            Move rm[500]; int rn=tmp.get_moves(rm);
            int risk=0;
            for(int k=0;k<rn;k++){
                int st=0;
                for(int r=rm[k].r1;r<=rm[k].r2;r++)
                    for(int c=rm[k].c1;c<=rm[k].c2;c++)
                        if(tmp.ownership[r][c]==player) st++;
                risk=max(risk,st);
            }
            if(nc-risk>best_next_cells-best_next_risk){
                best_next_cells=nc; best_next_risk=risk;
            }
        }

        float score = p.w_cells*cells
                    - p.w_risk*opp_steal
                    + p.w_cells*best_next_cells
                    + p.w_steal*0  // steal은 초반엔 없음
                    - p.w_risk*best_next_risk;

        if(score>best){best=score;bi=i;}
    }
    return moves[bi];
}

// 게임 끝까지 시뮬레이션 → 스코어차 (p1-p2)
int play_game(const Params& p1, const Params& p2){
    State s=make_random_board();
    int player=1;
    for(int d=0;d<300&&!s.is_terminal();d++){
        Move moves[500];
        int n=s.get_moves(moves);
        if(n==0){s.passes++;player=3-player;continue;}
        const Params& p=(player==1)?p1:p2;
        Move m=pick_move(s,player,p);
        if(m.r1<0){s.passes++;player=3-player;continue;}
        s.apply(m.r1,m.c1,m.r2,m.c2,player);
        s.passes=0;
        player=3-player;
    }
    return s.scores[0]-s.scores[1];
}

// 라운드 로빈 fitness
float fitness(const Params& p1, const Params& p2, int games=6){
    float total=0;
    for(int i=0;i<games;i++){
        if(i%2==0) total+=play_game(p1,p2);
        else        total-=play_game(p2,p1);
    }
    return total/games;
}

int main(){
    const int POP=30;       // 작게 해서 게임당 시간 확보
    const int GENS=300;
    const float MUT_RATE=0.5f;  // 돌연변이 높게
    const float MUT_DECAY=0.995f;

    vector<Params> pop(POP);
    for(auto& p:pop) p=Params::random();

    float mut_rate=MUT_RATE;
    Params best_ever=pop[0];
    float best_fitness=-1e9f;
    auto t_start=chrono::steady_clock::now();

    for(int gen=0;gen<GENS;gen++){
        vector<float> fits(POP,0.0f);
        for(int i=0;i<POP;i++)
            for(int j=i+1;j<POP;j++){
                float diff=fitness(pop[i],pop[j],6);
                fits[i]+=diff;
                fits[j]-=diff;
            }

        vector<int> idx(POP);
        iota(idx.begin(),idx.end(),0);
        sort(idx.begin(),idx.end(),[&](int a,int b){return fits[a]>fits[b];});

        if(fits[idx[0]]>best_fitness){
            best_fitness=fits[idx[0]];
            best_ever=pop[idx[0]];
        }

        auto now=chrono::steady_clock::now();
        double elapsed=chrono::duration<double>(now-t_start).count();
        double per_gen=elapsed/(gen+1);
        double rem=per_gen*(GENS-gen-1);
        printf("Gen %3d/%d | best_fit=%.2f | ", gen, GENS, fits[idx[0]]);
        pop[idx[0]].print();
        printf(" | 남은 %dm %ds\n", (int)(rem/60), (int)rem%60);
        fflush(stdout);

        int elite=POP/5;
        vector<Params> new_pop;
        for(int i=0;i<elite;i++) new_pop.push_back(pop[idx[i]]);
        uniform_int_distribution<int> sel(0,elite-1);
        while((int)new_pop.size()<POP){
            Params child=new_pop[sel(rng)].crossover(new_pop[sel(rng)]);
            child.mutate(mut_rate);
            new_pop.push_back(child);
        }
        pop=new_pop;
        mut_rate*=MUT_DECAY;
    }

    printf("\n===== 최종 결과 =====\n");
    best_ever.print();
    printf("\n");
    printf("C++ 하드코딩용:\n");
    printf("const float W_CELLS=%.4ff, W_STEAL=%.4ff, W_RISK=%.4ff;\n",
           best_ever.w_cells, best_ever.w_steal, best_ever.w_risk);
    return 0;
}