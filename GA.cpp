#include <iostream>
#include <vector>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <numeric>
#include <chrono>

using namespace std;

const int ROWS = 10;
const int COLS = 17;
const int TARGET = 10;
mt19937 rng(chrono::steady_clock::now().time_since_epoch().count());

// ================================
// 파라미터
// ================================
struct Params {
    float cell_size;  // 칸 크기
    float steal;      // 상대 칸 뺏기
    float expand;     // 내 영역 인접
    float block;      // 상대 영역 차단
    float center;     // 중앙 선호

    static Params random() {
        uniform_real_distribution<float> d(0.0f, 5.0f);
        return {d(rng), d(rng), d(rng), d(rng), d(rng)};
    }

    Params crossover(const Params& o) const {
        uniform_real_distribution<float> d(0.0f, 1.0f);
        float t = d(rng);
        return {
            cell_size*(1-t) + o.cell_size*t,
            steal    *(1-t) + o.steal    *t,
            expand   *(1-t) + o.expand   *t,
            block    *(1-t) + o.block    *t,
            center   *(1-t) + o.center   *t,
        };
    }

    void mutate(float rate) {
        normal_distribution<float> d(0.0f, 0.3f);
        uniform_real_distribution<float> u(0.0f, 1.0f);
        if(u(rng)<rate) cell_size = max(0.0f, cell_size + d(rng));
        if(u(rng)<rate) steal     = max(0.0f, steal     + d(rng));
        if(u(rng)<rate) expand    = max(0.0f, expand    + d(rng));
        if(u(rng)<rate) block     = max(0.0f, block     + d(rng));
        if(u(rng)<rate) center    = max(0.0f, center    + d(rng));
    }

    void print() const {
        printf("cell=%.3f steal=%.3f expand=%.3f block=%.3f center=%.3f",
               cell_size, steal, expand, block, center);
    }
};

// ================================
// 게임 상태
// ================================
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
                    if(r==r1) rf=true;
                    if(r==r2) rb=true;
                    if(c==c1) cf=true;
                    if(c==c2) cb=true;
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

// ================================
// 랜덤 보드 생성
// ================================
State make_random_board(){
    State s;
    memset(s.ownership,0,sizeof(s.ownership));
    s.scores[0]=s.scores[1]=0;
    s.passes=0;
    uniform_int_distribution<int> d(1,9);
    for(int r=0;r<ROWS;r++)
        for(int c=0;c<COLS;c++)
            s.board[r][c]=d(rng);
    s.build_prefix();
    return s;
}

// ================================
// 파라미터 기반 수 선택
// ================================
int pick_move(const State& s, const Move* moves, int n, int player, const Params& p){
    int opp = 3-player;
    float cx = (COLS-1)/2.0f, cy = (ROWS-1)/2.0f;
    float best=-1e9f;
    int bi=0;
    for(int i=0;i<n;i++){
        auto& m=moves[i];
        int cells=(m.r2-m.r1+1)*(m.c2-m.c1+1);

        // 뺏는 칸
        int steal=0;
        // 내 영역 인접 칸
        int expand=0;
        // 상대 영역 차단 (상대 인접)
        int block=0;

        for(int r=m.r1;r<=m.r2;r++)
            for(int c=m.c1;c<=m.c2;c++){
                if(s.ownership[r][c]==opp) steal++;
                // 인접 칸 확인
                int dr[]={-1,1,0,0};
                int dc[]={0,0,-1,1};
                for(int d=0;d<4;d++){
                    int nr=r+dr[d], nc=c+dc[d];
                    if(nr<0||nr>=ROWS||nc<0||nc>=COLS) continue;
                    if(s.ownership[nr][nc]==player) expand++;
                    if(s.ownership[nr][nc]==opp)    block++;
                }
            }

        // 중앙 근접도 (거리 역수)
        float mr=(m.r1+m.r2)/2.0f, mc=(m.c1+m.c2)/2.0f;
        float dist=abs(mr-cy)+abs(mc-cx);
        float center_score=1.0f/(1.0f+dist);

        float score = p.cell_size  * cells
                    + p.steal      * steal
                    + p.expand     * expand
                    + p.block      * block
                    + p.center     * center_score;

        if(score>best){best=score;bi=i;}
    }
    return bi;
}

// ================================
// 1게임 플레이 → 스코어차 반환 (p1 - p2)
// ================================
int play_game(const Params& p1, const Params& p2){
    State s = make_random_board();
    Move moves[500];
    int player=1;
    for(int d=0;d<200&&!s.is_terminal();d++){
        int n=s.get_moves(moves);
        if(n==0){ s.passes++; player=3-player; continue; }
        const Params& p=(player==1)?p1:p2;
        int bi=pick_move(s,moves,n,player,p);
        s.apply(moves[bi].r1,moves[bi].c1,moves[bi].r2,moves[bi].c2,player);
        s.passes=0;
        player=3-player;
    }
    return s.scores[0]-s.scores[1];
}

// ================================
// fitness: N게임 평균 스코어차
// ================================
float fitness(const Params& p, const Params& opponent, int games=20){
    float total=0;
    for(int i=0;i<games;i++){
        // 선공/후공 번갈아
        if(i%2==0) total+=play_game(p, opponent);
        else        total-=play_game(opponent, p);
    }
    return total/games;
}

// ================================
// GA 메인
// ================================
int main(){
    const int POP=50;
    const int GENS=1000;
    const int GAMES=30;
    const float MUT_RATE=0.3f;
    const float MUT_DECAY=0.995f;

    // 초기 개체군
    vector<Params> pop(POP);
    for(auto& p:pop) p=Params::random();

    float mut_rate=MUT_RATE;
    Params best_ever=pop[0];
    float best_fitness=-1e9f;
    auto t_start = chrono::steady_clock::now();

    for(int gen=0;gen<GENS;gen++){
        vector<float> fits(POP, 0.0f);
        // fitness 계산 - 모든 개체 vs 모든 개체 (라운드 로빈)
        fill(fits.begin(), fits.end(), 0.0f);
        for(int i=0;i<POP;i++)
            for(int j=i+1;j<POP;j++){
                float diff = fitness(pop[i], pop[j], 30);
                fits[i] += diff;
                fits[j] -= diff;
            }

        // 정렬
        vector<int> idx(POP);
        iota(idx.begin(),idx.end(),0);
        sort(idx.begin(),idx.end(),[&](int a,int b){return fits[a]>fits[b];});

        // best_ever = 현재 세대 1등
        if(fits[idx[0]] > best_fitness){
            best_fitness = fits[idx[0]];
            best_ever = pop[idx[0]];
        }

        // 출력
        auto now = chrono::steady_clock::now();
        double elapsed = chrono::duration<double>(now - t_start).count();
        double per_gen = elapsed / (gen + 1);
        double remaining = per_gen * (GENS - gen - 1);
        int rem_m = (int)(remaining / 60);
        int rem_s = (int)(remaining) % 60;
        printf("Gen %3d/%d | best_fit=%.2f | ", gen, GENS, fits[idx[0]]);
        pop[idx[0]].print();
        printf(" | 남은 %dm %ds\n", rem_m, rem_s);
        fflush(stdout);

        // 상위 20% 선택
        int elite=POP/5;
        vector<Params> new_pop;
        // 엘리트 보존
        for(int i=0;i<elite;i++) new_pop.push_back(pop[idx[i]]);

        // 교배로 나머지 채우기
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
    printf("const float W_CELL=%.4ff, W_STEAL=%.4ff, W_EXPAND=%.4ff, W_BLOCK=%.4ff, W_CENTER=%.4ff;\n",
           best_ever.cell_size, best_ever.steal, best_ever.expand, best_ever.block, best_ever.center);

    return 0;
}