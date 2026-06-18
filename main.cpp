#include <iostream>
#include <vector>
#include <string>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <cassert>

using namespace std;

// ================================
// 상수
// ================================
const int ROWS = 10;
const int COLS = 17;
const int TARGET = 10;
const int ACTION_SIZE = 8415;
const double C_PUCT = 1.5;

// ================================
// 인덱스 매핑 (r1<=r2, c1<=c2)
// ================================
int move_to_idx[ROWS][ROWS][COLS][COLS];
struct Move { int r1,c1,r2,c2; };
Move idx_to_move[ACTION_SIZE];

void init_index() {
    int i=0;
    for(int r1=0;r1<ROWS;r1++)
    for(int r2=r1;r2<ROWS;r2++)
    for(int c1=0;c1<COLS;c1++)
    for(int c2=c1;c2<COLS;c2++) {
        move_to_idx[r1][r2][c1][c2] = i;
        idx_to_move[i] = {r1,c1,r2,c2};
        i++;
    }
}

// ================================
// 신경망 레이어
// ================================

// Conv2d (3x3, padding=1)
void conv2d_3x3(const float* in, float* out, const float* w,
                int in_C, int out_C, int R, int C) {
    memset(out, 0, sizeof(float)*out_C*R*C);
    for(int oc=0;oc<out_C;oc++)
    for(int ic=0;ic<in_C;ic++)
    for(int kr=0;kr<3;kr++)
    for(int kc=0;kc<3;kc++) {
        float wv = w[((oc*in_C+ic)*3+kr)*3+kc];
        for(int r=0;r<R;r++)
        for(int c=0;c<C;c++) {
            int rr=r+kr-1, cc=c+kc-1;
            if(rr>=0&&rr<R&&cc>=0&&cc<C)
                out[(oc*R+r)*C+c] += wv * in[(ic*R+rr)*C+cc];
        }
    }
}

// Conv2d (1x1)
void conv2d_1x1(const float* in, float* out, const float* w,
                int in_C, int out_C, int R, int C) {
    memset(out, 0, sizeof(float)*out_C*R*C);
    for(int oc=0;oc<out_C;oc++)
    for(int ic=0;ic<in_C;ic++) {
        float wv = w[oc*in_C+ic];
        for(int i=0;i<R*C;i++)
            out[oc*R*C+i] += wv * in[ic*R*C+i];
    }
}

// BatchNorm2d (추론)
void batchnorm2d(float* x, const float* gamma, const float* beta,
                 const float* mean, const float* var,
                 int C, int RC, float eps=1e-5f) {
    for(int c=0;c<C;c++) {
        float scale = gamma[c] / sqrtf(var[c]+eps);
        float shift = beta[c] - mean[c]*scale;
        for(int i=0;i<RC;i++)
            x[c*RC+i] = x[c*RC+i]*scale + shift;
    }
}

// ReLU
void relu(float* x, int n) {
    for(int i=0;i<n;i++) x[i] = max(0.0f, x[i]);
}

// Linear
void linear(const float* in, float* out, const float* w, const float* b,
            int in_size, int out_size) {
    for(int i=0;i<out_size;i++) {
        float sum = b[i];
        for(int j=0;j<in_size;j++) sum += w[i*in_size+j] * in[j];
        out[i] = sum;
    }
}

// Log Softmax
void log_softmax(float* x, int n) {
    float max_v = *max_element(x, x+n);
    float sum = 0.0f;
    for(int i=0;i<n;i++) sum += expf(x[i]-max_v);
    float log_sum = logf(sum) + max_v;
    for(int i=0;i<n;i++) x[i] -= log_sum;
}

// ================================
// 신경망 가중치
// ================================
struct NeuralNet {
    int channels, num_res_blocks, policy_hidden;
    bool loaded = false;

    // 가중치 버퍼들
    // input conv
    vector<float> ic_w, ic_bn_g, ic_bn_b, ic_bn_m, ic_bn_v;

    // res blocks: 각 블록당 conv1, conv2
    struct ResWeights {
        vector<float> c1_w, c1_bn_g, c1_bn_b, c1_bn_m, c1_bn_v;
        vector<float> c2_w, c2_bn_g, c2_bn_b, c2_bn_m, c2_bn_v;
    };
    vector<ResWeights> res;

    // policy head
    vector<float> ph_c_w, ph_c_bn_g, ph_c_bn_b, ph_c_bn_m, ph_c_bn_v;
    vector<float> ph_fc1_w, ph_fc1_b;
    vector<float> ph_fc2_w, ph_fc2_b;

    // value head
    vector<float> vh_c_w, vh_c_bn_g, vh_c_bn_b, vh_c_bn_m, vh_c_bn_v;
    vector<float> vh_fc1_w, vh_fc1_b;
    vector<float> vh_fc2_w, vh_fc2_b;

    void read_tensor(ifstream& f, vector<float>& v) {
        int n; f.read((char*)&n, sizeof(int));
        v.resize(n);
        f.read((char*)v.data(), sizeof(float)*n);
    }

    void read_conv_bn(ifstream& f,
                      vector<float>& w, vector<float>& g, vector<float>& b,
                      vector<float>& m, vector<float>& v) {
        read_tensor(f, w);
        read_tensor(f, g);
        read_tensor(f, b);
        read_tensor(f, m);
        read_tensor(f, v);
    }

    bool load(const string& path) {
        ifstream f(path, ios::binary);
        if(!f.is_open()) return false;

        f.read((char*)&channels, sizeof(int));
        f.read((char*)&num_res_blocks, sizeof(int));
        f.read((char*)&policy_hidden, sizeof(int));

        read_conv_bn(f, ic_w, ic_bn_g, ic_bn_b, ic_bn_m, ic_bn_v);

        res.resize(num_res_blocks);
        for(auto& r : res) {
            read_conv_bn(f, r.c1_w, r.c1_bn_g, r.c1_bn_b, r.c1_bn_m, r.c1_bn_v);
            read_conv_bn(f, r.c2_w, r.c2_bn_g, r.c2_bn_b, r.c2_bn_m, r.c2_bn_v);
        }

        read_conv_bn(f, ph_c_w, ph_c_bn_g, ph_c_bn_b, ph_c_bn_m, ph_c_bn_v);
        read_tensor(f, ph_fc1_w); read_tensor(f, ph_fc1_b);
        read_tensor(f, ph_fc2_w); read_tensor(f, ph_fc2_b);

        read_conv_bn(f, vh_c_w, vh_c_bn_g, vh_c_bn_b, vh_c_bn_m, vh_c_bn_v);
        read_tensor(f, vh_fc1_w); read_tensor(f, vh_fc1_b);
        read_tensor(f, vh_fc2_w); read_tensor(f, vh_fc2_b);

        loaded = true;
        return true;
    }

    // forward: state(3×R×C) → policy(ACTION_SIZE), value(1)
    void forward(const float* state, float* policy, float& value) {
        int RC = ROWS*COLS;
        int CH = channels;

        vector<float> buf1(CH*RC), buf2(CH*RC), tmp(CH*RC);

        // Input conv + BN + ReLU
        conv2d_3x3(state, buf1.data(), ic_w.data(), 3, CH, ROWS, COLS);
        batchnorm2d(buf1.data(), ic_bn_g.data(), ic_bn_b.data(),
                    ic_bn_m.data(), ic_bn_v.data(), CH, RC);
        relu(buf1.data(), CH*RC);

        // ResBlocks
        for(auto& r : res) {
            // conv1 + BN + ReLU
            conv2d_3x3(buf1.data(), buf2.data(), r.c1_w.data(), CH, CH, ROWS, COLS);
            batchnorm2d(buf2.data(), r.c1_bn_g.data(), r.c1_bn_b.data(),
                        r.c1_bn_m.data(), r.c1_bn_v.data(), CH, RC);
            relu(buf2.data(), CH*RC);
            // conv2 + BN
            conv2d_3x3(buf2.data(), tmp.data(), r.c2_w.data(), CH, CH, ROWS, COLS);
            batchnorm2d(tmp.data(), r.c2_bn_g.data(), r.c2_bn_b.data(),
                        r.c2_bn_m.data(), r.c2_bn_v.data(), CH, RC);
            // residual + ReLU
            for(int i=0;i<CH*RC;i++) buf1[i] = buf1[i] + tmp[i];
            relu(buf1.data(), CH*RC);
        }

        // Policy head
        {
            vector<float> ph(8*RC), ph2(policy_hidden);
            conv2d_1x1(buf1.data(), ph.data(), ph_c_w.data(), CH, 8, ROWS, COLS);
            batchnorm2d(ph.data(), ph_c_bn_g.data(), ph_c_bn_b.data(),
                        ph_c_bn_m.data(), ph_c_bn_v.data(), 8, RC);
            relu(ph.data(), 8*RC);
            // fc1
            linear(ph.data(), ph2.data(), ph_fc1_w.data(), ph_fc1_b.data(),
                   8*RC, policy_hidden);
            relu(ph2.data(), policy_hidden);
            // fc2
            linear(ph2.data(), policy, ph_fc2_w.data(), ph_fc2_b.data(),
                   policy_hidden, ACTION_SIZE);
            log_softmax(policy, ACTION_SIZE);
        }

        // Value head
        {
            vector<float> vh(4*RC), vh2(64), vh3(1);
            conv2d_1x1(buf1.data(), vh.data(), vh_c_w.data(), CH, 4, ROWS, COLS);
            batchnorm2d(vh.data(), vh_c_bn_g.data(), vh_c_bn_b.data(),
                        vh_c_bn_m.data(), vh_c_bn_v.data(), 4, RC);
            relu(vh.data(), 4*RC);
            linear(vh.data(), vh2.data(), vh_fc1_w.data(), vh_fc1_b.data(), 4*RC, 64);
            relu(vh2.data(), 64);
            linear(vh2.data(), vh3.data(), vh_fc2_w.data(), vh_fc2_b.data(), 64, 1);
            value = tanhf(vh3[0]);
        }
    }
};

// ================================
// MCTS 노드
// ================================
struct MCTSNode {
    int r1,c1,r2,c2;   // -1이면 패스
    float prior;
    int visit_count;
    float value_sum;
    vector<MCTSNode*> children;
    MCTSNode* parent;
    bool is_expanded;

    MCTSNode(int r1=-1,int c1=-1,int r2=-1,int c2=-1,
             float prior=1.0f, MCTSNode* parent=nullptr)
        : r1(r1),c1(c1),r2(r2),c2(c2),prior(prior),
          visit_count(0),value_sum(0.0f),parent(parent),is_expanded(false) {}

    ~MCTSNode() { for(auto* c:children) delete c; }

    bool is_pass() const { return r1==-1; }

    float value() const {
        return visit_count>0 ? value_sum/visit_count : 0.0f;
    }

    float ucb(int parent_visits) const {
        return value() + C_PUCT * prior * sqrtf((float)parent_visits) / (1+visit_count);
    }
};

// ================================
// Game class
// ================================
class Game {
private:
    vector<vector<int>> board;
    vector<vector<int>> ownership;  // 0=없음, 1=나, 2=상대
    bool first;
    bool passed;
    int scores[2];
    int prefix[ROWS+1][COLS+1];
    NeuralNet* net;

    int my_player() const { return first ? 1 : 2; }
    int opp_player() const { return first ? 2 : 1; }

    void build_prefix() {
        memset(prefix, 0, sizeof(prefix));
        for(int r=0;r<ROWS;r++)
            for(int c=0;c<COLS;c++)
                prefix[r+1][c+1] = board[r][c]
                    + prefix[r][c+1]+prefix[r+1][c]-prefix[r][c];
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

    vector<Move> get_valid_moves() const {
        vector<Move> moves;
        for(int r1=0;r1<ROWS;r1++)
        for(int r2=r1;r2<ROWS;r2++){
            int c1=0;
            for(int c2=0;c2<COLS;c2++){
                int s=rect_sum(r1,c1,r2,c2);
                while(s>TARGET&&c1<c2){c1++;s=rect_sum(r1,c1,r2,c2);}
                if(s==TARGET&&c1<=c2&&check_edges(r1,c1,r2,c2))
                    moves.push_back({r1,c1,r2,c2});
            }
        }
        return moves;
    }

    void apply_internal(int r1,int c1,int r2,int c2,int player){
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

    // 신경망 입력 생성
    void get_state_tensor(float* out, int my_p) const {
        for(int r=0;r<ROWS;r++)
        for(int c=0;c<COLS;c++){
            out[0*ROWS*COLS + r*COLS+c] = board[r][c]/9.0f;
            out[1*ROWS*COLS + r*COLS+c] = (ownership[r][c]==my_p) ? 1.0f : 0.0f;
            out[2*ROWS*COLS + r*COLS+c] = (ownership[r][c]==(3-my_p)) ? 1.0f : 0.0f;
        }
    }

    // 노드 확장 (신경망 policy 사용)
    void expand(MCTSNode* node, const vector<Move>& moves,
                const float* policy) {
        for(auto& m : moves){
            float p = expf(policy[move_to_idx[m.r1][m.r2][m.c1][m.c2]]);
            node->children.push_back(
                new MCTSNode(m.r1,m.c1,m.r2,m.c2, p, node));
        }
        node->children.push_back(new MCTSNode(-1,-1,-1,-1, 0.05f, node));
        node->is_expanded = true;
    }

    // 휴리스틱 rollout (신경망 없이 빠르게)
    float rollout(vector<vector<int>> b, vector<vector<int>> own,
                  int sc[2], int player, int my_p, int depth_limit=40) {
        // 임시 prefix
        int pf[ROWS+1][COLS+1]={};
        auto build=[&](){
            for(int r=0;r<ROWS;r++)for(int c=0;c<COLS;c++)
                pf[r+1][c+1]=b[r][c]+pf[r][c+1]+pf[r+1][c]-pf[r][c];
        };
        auto rsum=[&](int r1,int c1,int r2,int c2){
            return pf[r2+1][c2+1]-pf[r1][c2+1]-pf[r2+1][c1]+pf[r1][c1];
        };
        auto cedge=[&](int r1,int c1,int r2,int c2){
            bool rf=false,rb=false,cf=false,cb=false;
            for(int r=r1;r<=r2;r++)for(int c=c1;c<=c2;c++)
                if(b[r][c]!=0){
                    if(r==r1)rf=true;if(r==r2)rb=true;
                    if(c==c1)cf=true;if(c==c2)cb=true;
                }
            return rf&&rb&&cf&&cb;
        };
        build();
        int passes=0;
        for(int d=0;d<depth_limit&&passes<2;d++){
            vector<Move> moves;
            for(int r1=0;r1<ROWS;r1++)for(int r2=r1;r2<ROWS;r2++){
                int c1=0;
                for(int c2=0;c2<COLS;c2++){
                    int s=rsum(r1,c1,r2,c2);
                    while(s>TARGET&&c1<c2){c1++;s=rsum(r1,c1,r2,c2);}
                    if(s==TARGET&&c1<=c2&&cedge(r1,c1,r2,c2))
                        moves.push_back({r1,c1,r2,c2});
                }
            }
            if(moves.empty()){passes++;player=3-player;continue;}
            passes=0;
            // 가장 많이 먹는 수 선택
            Move best=moves[0];
            int best_cells=0;
            for(auto& m:moves){
                int cells=(m.r2-m.r1+1)*(m.c2-m.c1+1);
                if(cells>best_cells){best_cells=cells;best=m;}
            }
            int cells=(best.r2-best.r1+1)*(best.c2-best.c1+1);
            for(int r=best.r1;r<=best.r2;r++)
                for(int c=best.c1;c<=best.c2;c++){
                    int prev=own[r][c];
                    if(prev!=0&&prev!=player) sc[prev-1]--;
                    own[r][c]=player; b[r][c]=0;
                }
            sc[player-1]+=cells;
            build();
            player=3-player;
        }
        int my_score=sc[my_p-1], opp_score=sc[2-my_p];
        if(my_score>opp_score) return 1.0f;
        if(my_score<opp_score) return -1.0f;
        return 0.0f;
    }

    // MCTS 시뮬레이션 1회
    float simulate(MCTSNode* root, int my_p) {
        MCTSNode* node = root;
        vector<MCTSNode*> path = {node};

        vector<vector<int>> b = board;
        vector<vector<int>> own = ownership;
        int sc[2] = {scores[0], scores[1]};
        int player = my_p;
        int passes = 0;

        // Selection
        while(node->is_expanded){
            if(node->children.empty()||passes>=2) break;
            MCTSNode* best=nullptr;
            float best_s=-1e18f;
            for(auto* child:node->children){
                float s=child->ucb(node->visit_count);
                if(s>best_s){best_s=s;best=child;}
            }
            if(!best) break;
            node=best; path.push_back(node);
            if(node->is_pass()){
                passes++;
            } else {
                passes=0;
                int cells=(node->r2-node->r1+1)*(node->c2-node->c1+1);
                for(int r=node->r1;r<=node->r2;r++)
                    for(int c=node->c1;c<=node->c2;c++){
                        int prev=own[r][c];
                        if(prev!=0&&prev!=player) sc[prev-1]--;
                        own[r][c]=player; b[r][c]=0;
                    }
                sc[player-1]+=cells;
            }
            player=3-player;
        }

        // Expansion + Evaluation
        float value;
        if(passes>=2){
            int my_score=sc[my_p-1], opp_score=sc[2-my_p];
            value = my_score>opp_score ? 1.0f : (my_score<opp_score ? -1.0f : 0.0f);
        } else if(net && net->loaded && !node->is_expanded){
            // 신경망으로 평가
            // 임시 게임 상태로 신경망 호출
            float state[3*ROWS*COLS]={};
            for(int r=0;r<ROWS;r++)for(int c=0;c<COLS;c++){
                state[r*COLS+c] = b[r][c]/9.0f;
                state[ROWS*COLS+r*COLS+c] = (own[r][c]==player)?1.0f:0.0f;
                state[2*ROWS*COLS+r*COLS+c] = (own[r][c]==(3-player))?1.0f:0.0f;
            }
            float policy[ACTION_SIZE];
            net->forward(state, policy, value);
            // value는 현재 플레이어 관점 → my_p 관점으로 변환
            if(player != my_p) value = -value;

            // 유효 수 구해서 확장
            // 임시 prefix
            int pf[ROWS+1][COLS+1]={};
            for(int r=0;r<ROWS;r++)for(int c=0;c<COLS;c++)
                pf[r+1][c+1]=b[r][c]+pf[r][c+1]+pf[r+1][c]-pf[r][c];
            auto rsum=[&](int r1,int c1,int r2,int c2){
                return pf[r2+1][c2+1]-pf[r1][c2+1]-pf[r2+1][c1]+pf[r1][c1];
            };
            auto cedge=[&](int r1,int c1,int r2,int c2){
                bool rf=false,rb=false,cf=false,cb=false;
                for(int r=r1;r<=r2;r++)for(int c=c1;c<=c2;c++)
                    if(b[r][c]!=0){
                        if(r==r1)rf=true;if(r==r2)rb=true;
                        if(c==c1)cf=true;if(c==c2)cb=true;
                    }
                return rf&&rb&&cf&&cb;
            };
            vector<Move> moves;
            for(int r1=0;r1<ROWS;r1++)for(int r2=r1;r2<ROWS;r2++){
                int c1=0;
                for(int c2=0;c2<COLS;c2++){
                    int s=rsum(r1,c1,r2,c2);
                    while(s>TARGET&&c1<c2){c1++;s=rsum(r1,c1,r2,c2);}
                    if(s==TARGET&&c1<=c2&&cedge(r1,c1,r2,c2))
                        moves.push_back({r1,c1,r2,c2});
                }
            }
            expand(node, moves, policy);
        } else {
            // 신경망 없으면 rollout
            value = rollout(b, own, sc, player, my_p);
        }

        // Backprop
        for(int i=(int)path.size()-1;i>=0;i--){
            path[i]->visit_count++;
            path[i]->value_sum += value;
            value = -value;
        }
        return value;
    }

public:
    Game() = default;

    Game(const vector<vector<int>>& b, bool first, NeuralNet* net)
        : board(b), first(first), passed(false), net(net) {
        ownership.assign(ROWS, vector<int>(COLS, 0));
        scores[0]=scores[1]=0;
        build_prefix();
    }

    // Checks if rectangle (r1, c1) ~ (r2, c2) is valid
    bool isValid(int r1, int c1, int r2, int c2)
    {
        int sums = 0;
        bool r1fit=false, c1fit=false, r2fit=false, c2fit=false;
        for(int r=r1;r<=r2;r++)
            for(int c=c1;c<=c2;c++)
                if(board[r][c]!=0){
                    sums+=board[r][c];
                    if(r==r1)r1fit=true; if(r==r2)r2fit=true;
                    if(c==c1)c1fit=true; if(c==c2)c2fit=true;
                }
        return (sums==10)&&r1fit&&r2fit&&c1fit&&c2fit;
    }

    // ================================================================
    // ===================== [REQUIRED IMPLEMENTATION] ================
    // ================================================================
    vector<int> calculateMove(int myTime, int /*oppTime*/)
    {
        int sims;
        if(myTime>6000)      sims=3000;
        else if(myTime>3000) sims=2000;
        else if(myTime>1000) sims=1000;
        else                 sims=500;

        int my_p = my_player();
        MCTSNode* root = new MCTSNode();

        // 루트 신경망 호출
        if(net && net->loaded){
            float state[3*ROWS*COLS];
            get_state_tensor(state, my_p);
            float policy[ACTION_SIZE];
            float value;
            net->forward(state, policy, value);
            auto moves = get_valid_moves();
            expand(root, moves, policy);
        }

        for(int i=0;i<sims;i++) simulate(root, my_p);

        MCTSNode* best=nullptr;
        for(auto* child:root->children){
            if(child->is_pass()) continue;
            if(!best||child->visit_count>best->visit_count) best=child;
        }

        vector<int> result={-1,-1,-1,-1};
        if(best&&best->visit_count>0)
            result={best->r1,best->c1,best->r2,best->c2};

        delete root;
        return result;
    }
    // =================== [REQUIRED IMPLEMENTATION END] =============

    void updateOpponentAction(const vector<int>& action, int /*time*/)
    {
        updateMove(action[0],action[1],action[2],action[3],false);
    }

    void updateMove(int r1,int c1,int r2,int c2,bool isMyMove)
    {
        if(r1==-1&&c1==-1&&r2==-1&&c2==-1){
            passed=true; return;
        }
        int player = isMyMove ? my_player() : opp_player();
        apply_internal(r1,c1,r2,c2,player);
        passed=false;
    }
};

// ================================
// main
// ================================
int main()
{
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    init_index();

    NeuralNet net;
    // 바이너리 파일 로드
    string model_path = "./model_weights.bin";
    if(net.load(model_path)){
        cerr << "모델 로드 성공 (ch=" << net.channels
             << ", blocks=" << net.num_res_blocks << ")\n";
    } else {
        cerr << "모델 없음 → 휴리스틱 MCTS로 동작\n";
    }

    Game game;
    bool first = false;

    while(true)
    {
        string line;
        getline(cin, line);
        istringstream iss(line);
        string command;
        if(!(iss>>command)) continue;

        if(command=="READY"){
            string turn; iss>>turn;
            first=(turn=="FIRST");
            cout<<"OK"<<endl;
            continue;
        }
        if(command=="INIT"){
            vector<vector<int>> board;
            string row;
            while(iss>>row){
                vector<int> boardRow;
                for(char c:row) boardRow.push_back(c-'0');
                board.push_back(boardRow);
            }
            game=Game(board,first,&net);
            continue;
        }
        if(command=="TIME"){
            int myTime,oppTime; iss>>myTime>>oppTime;
            vector<int> ret=game.calculateMove(myTime,oppTime);
            game.updateMove(ret[0],ret[1],ret[2],ret[3],true);
            cout<<ret[0]<<" "<<ret[1]<<" "<<ret[2]<<" "<<ret[3]<<endl;
            continue;
        }
        if(command=="OPP"){
            int r1,c1,r2,c2,time;
            iss>>r1>>c1>>r2>>c2>>time;
            game.updateOpponentAction({r1,c1,r2,c2},time);
            continue;
        }
        if(command=="FINISH") break;

        cerr<<"Invalid command: "<<command<<endl;
        return 1;
    }
    return 0;
}