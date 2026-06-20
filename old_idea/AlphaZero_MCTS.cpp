#include <iostream>
#include <vector>
#include <string>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <chrono>
#include <filesystem>

using namespace std;

const int ROWS = 10;
const int COLS = 17;
const int RC = ROWS * COLS;
const int TARGET = 10;
const int ACTION_SIZE = 8415;
const double C_PUCT = 1.5;

// ================================
// 로거
// ================================
ofstream g_log;
void log_init(){
    filesystem::create_directories("./logs");
    g_log.open("./logs/log.txt", ios::app);
    g_log << "===== 시작 =====\n";
    g_log.flush();
}
template<typename T>
void log(const T& msg){
    if(g_log.is_open()){ g_log << msg << "\n"; g_log.flush(); }
}

// ================================
// 인덱스 매핑
// ================================
int move_to_idx[ROWS][ROWS][COLS][COLS];
struct Move { int r1,c1,r2,c2; };
Move idx_to_move[ACTION_SIZE];

void init_index(){
    int i=0;
    for(int r1=0;r1<ROWS;r1++)
    for(int r2=r1;r2<ROWS;r2++)
    for(int c1=0;c1<COLS;c1++)
    for(int c2=c1;c2<COLS;c2++){
        move_to_idx[r1][r2][c1][c2]=i;
        idx_to_move[i]={r1,c1,r2,c2};
        i++;
    }
}

// ================================
// 게임 상태
// ================================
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
        int cells=(r2-r1+1)*(c2-c1+1);
        for(int r=r1;r<=r2;r++)
            for(int c=c1;c<=c2;c++){
                int prev=ownership[r][c];
                if(prev!=0&&prev!=player) scores[prev-1]--;
                ownership[r][c]=player;
                board[r][c]=0;
            }
        scores[player-1]+=cells;
        build_prefix();
    }
    bool is_terminal() const { return passes>=2; }
};

// ================================
// 신경망 - BN Fusion + 최적화
// ================================

// BN을 conv 가중치에 흡수시킨 fused conv
// layout: [out_C][in_C][3][3] → 사용 시 fused bias 포함
struct FusedConv3x3 {
    int in_C, out_C;
    // fused weight: w_fused[oc][ic][kr][kc] = w * (gamma/sqrt(var+eps))
    vector<float> w; // [out_C * in_C * 9]
    // fused bias: b_fused[oc] = beta - mean * gamma/sqrt(var+eps)
    vector<float> b; // [out_C]

    void build(const vector<float>& raw_w,
               const vector<float>& gamma, const vector<float>& beta,
               const vector<float>& mean,  const vector<float>& var,
               int iC, int oC){
        in_C=iC; out_C=oC;
        w.resize(oC*iC*9);
        b.resize(oC);
        for(int oc=0;oc<oC;oc++){
            float scale = gamma[oc] / sqrtf(var[oc]+1e-5f);
            b[oc] = beta[oc] - mean[oc]*scale;
            for(int ic=0;ic<iC;ic++)
                for(int k=0;k<9;k++)
                    w[(oc*iC+ic)*9+k] = raw_w[(oc*iC+ic)*9+k] * scale;
        }
    }

    // in/out layout: [C][ROWS][COLS] → row-major
    void forward(const float* __restrict__ in, float* __restrict__ out) const {
        // bias 초기화
        for(int oc=0;oc<out_C;oc++){
            float bv=b[oc];
            float* op=out+oc*RC;
            for(int i=0;i<RC;i++) op[i]=bv;
        }
        // conv: 루프 순서를 ic→kr→kc→oc→r→c 로 재배치 → 캐시 친화적
        for(int ic=0;ic<in_C;ic++){
            const float* ip=in+ic*RC;
            for(int kr=0;kr<3;kr++)
            for(int kc=0;kc<3;kc++){
                int r_start=max(0,-kr+1), r_end=min(ROWS, ROWS-kr+1);
                int c_start=max(0,-kc+1), c_end=min(COLS, COLS-kc+1);
                for(int oc=0;oc<out_C;oc++){
                    float wv=w[(oc*in_C+ic)*9+kr*3+kc];
                    if(wv==0.0f) continue;
                    float* op=out+oc*RC;
                    // r,c 루프: 연속 메모리 접근
                    for(int r=r_start;r<r_end;r++){
                        int ir=(r+kr-1)*COLS+kc-1;
                        int or_=r*COLS;
                        for(int c=c_start;c<c_end;c++){
                            op[or_+c]+=wv*ip[ir+c];
                        }
                    }
                }
            }
        }
        // ReLU
        for(int i=0;i<out_C*RC;i++) out[i]=out[i]>0.0f?out[i]:0.0f;
    }

    // ResBlock 두번째 conv: ReLU 없이 + residual add
    void forward_noBN_noReLU(const float* __restrict__ in, float* __restrict__ out) const {
        for(int oc=0;oc<out_C;oc++){
            float bv=b[oc];
            float* op=out+oc*RC;
            for(int i=0;i<RC;i++) op[i]+=bv; // residual에 bias만 더함
        }
        for(int ic=0;ic<in_C;ic++){
            const float* ip=in+ic*RC;
            for(int kr=0;kr<3;kr++)
            for(int kc=0;kc<3;kc++){
                int r_start=max(0,-kr+1), r_end=min(ROWS, ROWS-kr+1);
                int c_start=max(0,-kc+1), c_end=min(COLS, COLS-kc+1);
                for(int oc=0;oc<out_C;oc++){
                    float wv=w[(oc*in_C+ic)*9+kr*3+kc];
                    if(wv==0.0f) continue;
                    float* op=out+oc*RC;
                    for(int r=r_start;r<r_end;r++){
                        int ir=(r+kr-1)*COLS+kc-1;
                        int or_=r*COLS;
                        for(int c=c_start;c<c_end;c++){
                            op[or_+c]+=wv*ip[ir+c];
                        }
                    }
                }
            }
        }
    }
};

struct FusedConv1x1 {
    int in_C, out_C;
    vector<float> w; // [out_C * in_C]
    vector<float> b; // [out_C]

    void build(const vector<float>& raw_w,
               const vector<float>& gamma, const vector<float>& beta,
               const vector<float>& mean,  const vector<float>& var,
               int iC, int oC){
        in_C=iC; out_C=oC;
        w.resize(oC*iC);
        b.resize(oC);
        for(int oc=0;oc<oC;oc++){
            float scale=gamma[oc]/sqrtf(var[oc]+1e-5f);
            b[oc]=beta[oc]-mean[oc]*scale;
            for(int ic=0;ic<iC;ic++)
                w[oc*iC+ic]=raw_w[oc*iC+ic]*scale;
        }
    }

    void forward(const float* __restrict__ in, float* __restrict__ out) const {
        for(int oc=0;oc<out_C;oc++){
            float bv=b[oc];
            float* op=out+oc*RC;
            for(int i=0;i<RC;i++) op[i]=bv;
        }
        // [out_C][in_C] x [in_C][RC] → [out_C][RC]
        for(int ic=0;ic<in_C;ic++){
            const float* ip=in+ic*RC;
            for(int oc=0;oc<out_C;oc++){
                float wv=w[oc*in_C+ic];
                float* op=out+oc*RC;
                for(int i=0;i<RC;i++) op[i]+=wv*ip[i];
            }
        }
        // ReLU
        for(int i=0;i<out_C*RC;i++) out[i]=out[i]>0.0f?out[i]:0.0f;
    }
};

struct NeuralNet {
    int channels, num_res_blocks, policy_hidden;
    bool loaded=false;

    FusedConv3x3 ic;
    struct ResBlock { FusedConv3x3 c1, c2; };
    vector<ResBlock> res;
    FusedConv1x1 ph_conv;

    // policy head fc layers (fused BN already done in ph_conv)
    vector<float> ph_f1w, ph_f1b; // [policy_hidden][8*RC]
    vector<float> ph_f2w, ph_f2b; // [ACTION_SIZE][policy_hidden]

    // value head (안 씀, 로드만)
    vector<float> _vh_dummy;

    // 임시 버퍼 (static)
    static constexpr int MAX_CH = 64;
    alignas(64) float buf1[MAX_CH*RC];
    alignas(64) float buf2[MAX_CH*RC];
    alignas(64) float tmp[MAX_CH*RC];
    alignas(64) float ph_out[8*RC];

    void read_t(ifstream& f, vector<float>& v){
        int n; f.read((char*)&n,4);
        v.resize(n); f.read((char*)v.data(),4*n);
    }

    bool load(const string& path){
        ifstream f(path, ios::binary);
        if(!f.is_open()){ log("모델 로드 실패: "+path); return false; }

        f.read((char*)&channels,4);
        f.read((char*)&num_res_blocks,4);
        f.read((char*)&policy_hidden,4);

        // 임시 로드용
        vector<float> w,g,b,m,v;
        auto rcbn=[&](){ read_t(f,w);read_t(f,g);read_t(f,b);read_t(f,m);read_t(f,v); };

        // initial conv
        rcbn(); ic.build(w,g,b,m,v, 3, channels);

        // res blocks
        res.resize(num_res_blocks);
        for(auto& r:res){
            rcbn(); r.c1.build(w,g,b,m,v, channels,channels);
            rcbn(); r.c2.build(w,g,b,m,v, channels,channels);
        }

        // policy head conv (1x1, 8 out channels)
        rcbn(); ph_conv.build(w,g,b,m,v, channels, 8);

        // policy head fc1
        read_t(f,ph_f1w); read_t(f,ph_f1b);
        // policy head fc2
        read_t(f,ph_f2w); read_t(f,ph_f2b);

        // value head (skip: 읽기만)
        rcbn();
        read_t(f,_vh_dummy); read_t(f,_vh_dummy);
        read_t(f,_vh_dummy); read_t(f,_vh_dummy);

        loaded=true;
        log("모델 로드 성공: ch="+to_string(channels)
            +", blocks="+to_string(num_res_blocks)
            +", hidden="+to_string(policy_hidden));
        return true;
    }

    void get_policy(const float* state, float* policy){
        const int CH=channels;

        // initial conv + BN + ReLU (fused)
        ic.forward(state, buf1);

        // res blocks
        for(auto& r:res){
            // c1: conv+BN+ReLU
            r.c1.forward(buf1, buf2);
            // c2: conv+BN (no ReLU yet) + residual
            // buf2 → tmp, then tmp += buf1
            memcpy(tmp, buf1, sizeof(float)*CH*RC); // residual copy
            r.c2.forward_noBN_noReLU(buf2, tmp);
            // ReLU(residual + c2_out)
            for(int i=0;i<CH*RC;i++) buf1[i]=tmp[i]>0.0f?tmp[i]:0.0f;
        }

        // policy head conv 1x1 + BN + ReLU
        ph_conv.forward(buf1, ph_out);

        // fc1: [policy_hidden][8*RC] x [8*RC] → [policy_hidden]
        const int flat=8*RC;
        vector<float> fc1(policy_hidden);
        for(int i=0;i<policy_hidden;i++){
            float s=ph_f1b[i];
            const float* row=ph_f1w.data()+i*flat;
            for(int j=0;j<flat;j++) s+=row[j]*ph_out[j];
            fc1[i]=s>0.0f?s:0.0f; // ReLU
        }

        // fc2: [ACTION_SIZE][policy_hidden] x [policy_hidden] → policy
        for(int i=0;i<ACTION_SIZE;i++){
            float s=ph_f2b[i];
            const float* row=ph_f2w.data()+i*policy_hidden;
            for(int j=0;j<policy_hidden;j++) s+=row[j]*fc1[j];
            policy[i]=s;
        }

        // log_softmax
        float mx=*max_element(policy,policy+ACTION_SIZE);
        float sum=0; for(int i=0;i<ACTION_SIZE;i++) sum+=expf(policy[i]-mx);
        float ls=logf(sum)+mx;
        for(int i=0;i<ACTION_SIZE;i++) policy[i]-=ls;
    }
};

// ================================
// MCTS
// ================================
struct MCTSNode {
    int r1,c1,r2,c2;
    float prior;
    int visit_count;
    float value_sum;
    vector<MCTSNode*> children;
    MCTSNode* parent;
    bool is_expanded;

    MCTSNode(int r1=-1,int c1=-1,int r2=-1,int c2=-1,
             float prior=1.0f,MCTSNode* parent=nullptr)
        : r1(r1),c1(c1),r2(r2),c2(c2),prior(prior),
          visit_count(0),value_sum(0.0f),parent(parent),is_expanded(false){}
    ~MCTSNode(){ for(auto* c:children) delete c; }
    bool is_pass() const { return r1==-1; }
    float value() const { return visit_count>0?value_sum/visit_count:0.0f; }
    float ucb(int pv) const {
        return value()+C_PUCT*prior*sqrtf((float)pv)/(1+visit_count);
    }
};

// ================================
// Game
// ================================
class Game {
private:
    State st;
    bool first;
    bool passed;
    NeuralNet* net;
    int turn_count;

    int my_player() const { return first?1:2; }
    int opp_player() const { return first?2:1; }

    void get_state_tensor(float* out, int my_p) const {
        for(int r=0;r<ROWS;r++)
        for(int c=0;c<COLS;c++){
            out[r*COLS+c]             = st.board[r][c]/9.0f;
            out[RC+r*COLS+c]          = (st.ownership[r][c]==my_p)?1.0f:0.0f;
            out[2*RC+r*COLS+c]        = (st.ownership[r][c]==(3-my_p))?1.0f:0.0f;
        }
    }

    void expand_root(MCTSNode* node, const Move* moves, int n, const float* policy){
        for(int i=0;i<n;i++){
            auto& m=moves[i];
            float p=expf(policy[move_to_idx[m.r1][m.r2][m.c1][m.c2]]);
            node->children.push_back(new MCTSNode(m.r1,m.c1,m.r2,m.c2,p,node));
        }
        node->children.push_back(new MCTSNode(-1,-1,-1,-1,0.05f,node));
        node->is_expanded=true;
    }

    void expand_node(MCTSNode* node, const Move* moves, int n, int){
        float total=0;
        for(int i=0;i<n;i++){
            float h=(float)((moves[i].r2-moves[i].r1+1)*(moves[i].c2-moves[i].c1+1));
            total+=h;
        }
        for(int i=0;i<n;i++){
            auto& m=moves[i];
            float p=((float)((m.r2-m.r1+1)*(m.c2-m.c1+1)))/total;
            node->children.push_back(new MCTSNode(m.r1,m.c1,m.r2,m.c2,p,node));
        }
        node->children.push_back(new MCTSNode(-1,-1,-1,-1,0.01f,node));
        node->is_expanded=true;
    }

    float rollout(State s, int player, int my_p){
        Move moves[500];
        int opp = 3 - player;
        for(int d=0;d<60&&!s.is_terminal();d++){
            int n=s.get_moves(moves);
            if(n==0){ s.passes++; player=3-player; opp=3-opp; continue; }
            int bi=0;
            float best_score=-1e9f;
            for(int i=0;i<n;i++){
                auto& m=moves[i];
                int cells=(m.r2-m.r1+1)*(m.c2-m.c1+1);
                // 뺏는 칸 수 계산
                int steal=0;
                for(int r=m.r1;r<=m.r2;r++)
                    for(int c=m.c1;c<=m.c2;c++)
                        if(s.ownership[r][c]==opp) steal++;
                // 점수: 칸 크기 + 뺏는 칸 × 2 (뺏으면 내꺼+1, 상대꺼-1 = 2점 효과)
                float score = cells + steal * 2.0f;
                if(score>best_score){best_score=score;bi=i;}
            }
            s.apply(moves[bi].r1,moves[bi].c1,moves[bi].r2,moves[bi].c2,player);
            s.passes=0;
            player=3-player;
            opp=3-opp;
        }
        int my=s.scores[my_p-1],op=s.scores[2-my_p];
        return my>op?1.0f:(my<op?-1.0f:0.0f);
    }

    float simulate(MCTSNode* root, int my_p){
        MCTSNode* node=root;
        vector<MCTSNode*> path={node};
        State s=st;
        int player=my_p;

        while(node->is_expanded&&!s.is_terminal()){
            MCTSNode* best=nullptr;
            float best_s=-1e18f;
            for(auto* ch:node->children){
                float sc=ch->ucb(node->visit_count);
                if(sc>best_s){best_s=sc;best=ch;}
            }
            if(!best) break;
            node=best; path.push_back(node);
            if(node->is_pass()){ s.passes++; }
            else { s.apply(node->r1,node->c1,node->r2,node->c2,player); s.passes=0; }
            player=3-player;
        }

        float value;
        if(s.is_terminal()){
            int my=s.scores[my_p-1],op=s.scores[2-my_p];
            value=my>op?1.0f:(my<op?-1.0f:0.0f);
        } else {
            Move moves[500];
            int n=s.get_moves(moves);
            if(!node->is_expanded) expand_node(node,moves,n,player);
            value=rollout(s,player,my_p);
        }

        for(int i=(int)path.size()-1;i>=0;i--){
            path[i]->visit_count++;
            path[i]->value_sum+=value;
            value=-value;
        }
        return value;
    }

public:
    Game()=default;

    Game(const vector<vector<int>>& b, bool first, NeuralNet* net)
        : first(first),passed(false),net(net),turn_count(0){
        memset(st.ownership,0,sizeof(st.ownership));
        st.scores[0]=st.scores[1]=0;
        st.passes=0;
        for(int r=0;r<ROWS;r++)
            for(int c=0;c<COLS;c++)
                st.board[r][c]=b[r][c];
        st.build_prefix();
        log("게임 시작: "+string(first?"FIRST":"SECOND"));
    }

    vector<int> calculateMove(int myTime, int){
        auto t_start=chrono::high_resolution_clock::now();
        const int FIXED_SIMS=100;

        int my_p=my_player();
        MCTSNode* root=new MCTSNode();

        Move moves[500];
        int n_moves=st.get_moves(moves);

        if(net&&net->loaded){
            float state[3*RC];
            get_state_tensor(state,my_p);
            static float policy[ACTION_SIZE];
            net->get_policy(state,policy);
            expand_root(root,moves,n_moves,policy);
        } else {
            expand_node(root,moves,n_moves,my_p);
        }

        int sims=0;
        for(int i=0;i<FIXED_SIMS;i++){
            simulate(root,my_p);
            sims++;
        }

        auto t_end=chrono::high_resolution_clock::now();
        int ms=(int)chrono::duration<double,milli>(t_end-t_start).count();

        MCTSNode* best=nullptr;
        for(auto* ch:root->children){
            if(ch->is_pass()) continue;
            if(!best||ch->visit_count>best->visit_count) best=ch;
        }

        vector<int> result={-1,-1,-1,-1};
        if(best&&best->visit_count>0)
            result={best->r1,best->c1,best->r2,best->c2};

        turn_count++;
        log("[턴"+to_string(turn_count)+"] "
            +to_string(ms)+"ms, 시뮬: "+to_string(sims)+"회"
            +", 남은시간: "+to_string(myTime)+"ms"
            +", 스코어 내:"+to_string(st.scores[my_p-1])
            +" 상대:"+to_string(st.scores[2-my_p]));

        delete root;
        return result;
    }

    void updateOpponentAction(const vector<int>& action,int){
        updateMove(action[0],action[1],action[2],action[3],false);
    }
    void updateMove(int r1,int c1,int r2,int c2,bool isMyMove){
        if(r1==-1&&c1==-1&&r2==-1&&c2==-1){passed=true;return;}
        int player=isMyMove?my_player():opp_player();
        st.apply(r1,c1,r2,c2,player);
        st.passes=0;
        passed=false;
    }
};

int main(){
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    log_init();
    init_index();

    NeuralNet net;
    net.load("./data.bin");

    Game game;
    bool first=false;

    while(true){
        string line;
        getline(cin,line);
        istringstream iss(line);
        string command;
        if(!(iss>>command)) continue;

        if(command=="READY"){
            string turn; iss>>turn;
            first=(turn=="FIRST");
            cout<<"OK"<<endl;
        } else if(command=="INIT"){
            vector<vector<int>> board;
            string row;
            while(iss>>row){
                vector<int> br;
                for(char c:row) br.push_back(c-'0');
                board.push_back(br);
            }
            game=Game(board,first,&net);
        } else if(command=="TIME"){
            int myTime,oppTime; iss>>myTime>>oppTime;
            vector<int> ret=game.calculateMove(myTime,oppTime);
            game.updateMove(ret[0],ret[1],ret[2],ret[3],true);
            cout<<ret[0]<<" "<<ret[1]<<" "<<ret[2]<<" "<<ret[3]<<endl;
        } else if(command=="OPP"){
            int r1,c1,r2,c2,t; iss>>r1>>c1>>r2>>c2>>t;
            game.updateOpponentAction({r1,c1,r2,c2},t);
        } else if(command=="FINISH"){
            log("===== 종료 =====");
            break;
        }
    }
    return 0;
}