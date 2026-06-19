#include <iostream>
#include <vector>
#include <string>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <chrono>
#include <filesystem>
#include <fstream>

using namespace std;

const int ROWS = 10;
const int COLS = 17;
const int RC = ROWS * COLS;
const int TARGET = 10;
const double C_PUCT = 1.5;

// ================================
// GA로 찾은 파라미터 (여기만 바꾸면 됨)
// ================================
const float W_CELL   = 4.0f;
const float W_STEAL  = 3.0f;
const float W_EXPAND = 1.5f;
const float W_BLOCK  = 0.5f;
const float W_CENTER = 2.5f;
// ================================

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
struct Move { int r1,c1,r2,c2; };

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
// 수 평가 (GA 파라미터 적용)
// ================================
float eval_move(const State& s, const Move& m, int player){
    int opp = 3-player;
    int cells = (m.r2-m.r1+1)*(m.c2-m.c1+1);
    int steal=0, expand=0, block=0;

    for(int r=m.r1;r<=m.r2;r++)
        for(int c=m.c1;c<=m.c2;c++){
            if(s.ownership[r][c]==opp) steal++;
            const int dr[]={-1,1,0,0};
            const int dc[]={0,0,-1,1};
            for(int d=0;d<4;d++){
                int nr=r+dr[d], nc=c+dc[d];
                if(nr<0||nr>=ROWS||nc<0||nc>=COLS) continue;
                if(s.ownership[nr][nc]==player) expand++;
                if(s.ownership[nr][nc]==opp)    block++;
            }
        }

    float mr=(m.r1+m.r2)/2.0f, mc=(m.c1+m.c2)/2.0f;
    float cx=(COLS-1)/2.0f, cy=(ROWS-1)/2.0f;
    float center = 1.0f/(1.0f+abs(mr-cy)+abs(mc-cx));

    return W_CELL*cells + W_STEAL*steal + W_EXPAND*expand
         + W_BLOCK*block + W_CENTER*center;
}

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

class Game {
private:
    State st;
    bool first;
    bool passed;
    int turn_count;

    int my_player() const { return first?1:2; }
    int opp_player() const { return first?2:1; }

    void expand_node(MCTSNode* node, const Move* moves, int n, int player){
        // prior = eval_move 점수 기반 (softmax 대신 비례)
        vector<float> scores(n);
        float total=0;
        for(int i=0;i<n;i++){
            scores[i]=eval_move(st,moves[i],player);
            scores[i]=max(scores[i],0.01f);
            total+=scores[i];
        }
        for(int i=0;i<n;i++){
            auto& m=moves[i];
            node->children.push_back(
                new MCTSNode(m.r1,m.c1,m.r2,m.c2,scores[i]/total,node));
        }
        node->children.push_back(new MCTSNode(-1,-1,-1,-1,0.01f,node));
        node->is_expanded=true;
    }

    float rollout(State s, int player, int my_p){
        Move moves[500];
        int opp=3-player;
        for(int d=0;d<200&&!s.is_terminal();d++){
            int n=s.get_moves(moves);
            if(n==0){ s.passes++; player=3-player; opp=3-opp; continue; }
            int bi=0;
            float best=-1e9f;
            for(int i=0;i<n;i++){
                float sc=eval_move(s,moves[i],player);
                if(sc>best){best=sc;bi=i;}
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

    Game(const vector<vector<int>>& b, bool first)
        : first(first),passed(false),turn_count(0){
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

        int my_p=my_player();
        MCTSNode* root=new MCTSNode();

        Move moves[500];
        int n_moves=st.get_moves(moves);
        expand_node(root,moves,n_moves,my_p);

        int sims=0;
        while(true){
            auto now=chrono::high_resolution_clock::now();
            double elapsed=chrono::duration<double,milli>(now-t_start).count();
            if(elapsed>=300.0) break;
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
            +", 남은: "+to_string(myTime)+"ms"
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
    log("파라미터: cell="+to_string(W_CELL)+" steal="+to_string(W_STEAL)
        +" expand="+to_string(W_EXPAND)+" block="+to_string(W_BLOCK)
        +" center="+to_string(W_CENTER));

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
            game=Game(board,first);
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