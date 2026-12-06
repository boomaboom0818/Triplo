from dataclasses import replace
from types import SimpleNamespace

from poker.game import Observation
from poker.v11_candidates import CandidatePolicy,FoldExploit,SizeAwareRangeModel,pressure_features
from poker.equity_policy import opponent_ranges
from poker.fast_eval import CARD_ID


def spot():
    history=((2,2,0,5,3,2),(3,3,0,'fold',8,5),(4,4,0,'fold',8,5),
             (5,5,0,15,8,5),(0,0,0,'fold',23,14),(1,1,0,'fold',23,13),
             (2,2,0,25,23,10))
    return Observation(5,5,('Qs','Js'),(),(500,)*6,(False,False,True,False,False,True),48,10,0,('call','fold',50,100),history)


class Inner:
    def __init__(self,action):
        self.action=action
        self.fallback=SimpleNamespace(last=None)
    def act(self,o,**kwargs):return self.action


def test_fourbet_defense_limits_price_hand_class_players_and_existing_actions():
    o=spot();p=CandidatePolicy(Inner('fold'),fourbet_price=.20)
    assert p.act(o)=='call'
    assert p.act(replace(o,call=30))=='fold'
    assert p.act(replace(o,hole=('7c','2d')))=='fold'
    assert p.act(replace(o,active=(True,False,True,False,False,True)))=='fold'
    assert CandidatePolicy(Inner(50),fourbet_price=.20).act(o)==50


def test_shadow_records_without_changing_action():
    p=CandidatePolicy(Inner('fold'),fourbet_price=.25,shadow=True)
    assert p.act(spot())=='fold'
    assert p.opportunities['fourbet']==1
    assert not p.changes


def test_size_features_distinguish_public_bet_amount_and_raise_count():
    o=replace(spot(),street=1,board=('2c','8d','Kh'),history=((2,2,1,40,20,0),))
    assert pressure_features(o,2)==((1,1.0),)
    assert not pressure_features(replace(o,history=((2,2,1,10,20,0),)),2)
    r=replace(o,history=((5,5,1,10,20,0),(2,2,1,40,30,10)))
    assert pressure_features(r,2)==((1,.5),)


def test_range_overlay_zero_is_identity_and_positive_changes_weights():
    class Base:
        positions={2:'villain'}
        def bind(self,names):self.positions=names
        def ranges(self,o,known,board,opponents):return opponent_ranges(o,known,board,opponents,'v3')
    o=replace(spot(),street=1,board=('2c','8d','Kh'),history=((2,2,1,40,20,0),))
    known=tuple(CARD_ID[c] for c in o.hole+o.board);board=tuple(CARD_ID[c] for c in o.board)
    base=Base().ranges(o,known,board,[2])
    assert SizeAwareRangeModel(Base(),strength=0).ranges(o,known,board,[2])==base
    assert SizeAwareRangeModel(Base()).ranges(o,known,board,[2])!=base
    fish=SizeAwareRangeModel(Base(),nonfish_only=True);fish.fish_seats={2}
    assert fish.ranges(o,known,board,[2])==base


def test_steal_needs_evidence_for_every_remaining_player_and_exact_size():
    o=replace(spot(),hole=('Jc','9c'),history=((2,2,0,'fold',3,2),(3,3,0,'fold',3,2),(4,4,0,'fold',3,2)),
              pot=3,call=2,legal=('call','fold',5,7),active=(True,True,False,False,False,True))
    p=FoldExploit({'a':(1000,950),'b':(1000,950)},{0:'a',1:'b'})
    assert p.propose(o,'fold')==5
    assert p.propose(o,'call') is None
    assert p.propose(replace(o,legal=('fold',4,7)),'fold') is None
    p.bind({0:'a',1:'unknown'})
    assert p.propose(o,'fold') is None


def test_live_adapter_binds_fish_positions_after_short_handed_padding():
    from scripts.openpoker_client import opponent_profiles
    class Base:
        def bind(self,names):self.positions=names
    model=SizeAwareRangeModel(Base(),nonfish_only=True)
    fb=SimpleNamespace(RANGE_MODEL=model,fish_lookup=lambda n:n=='station')
    seats=[{'name':'station','folded':False},{'name':'hero','folded':False},
           {'name':'regular','folded':False},{'name':'folded','folded':True}]
    opponent_profiles(fb,seats,pad=2,position=1)
    assert model.positions=={0:'station',4:'regular'}
    assert model.fish_seats=={0}


def test_live_adapter_size_diagnostics_do_not_leak_into_action():
    from scripts.openpoker_client import decision
    class Model:
        nonfish_only=True
        strength=.35
        fish_seats=set()
        def bind(self,names):pass
    class Policy:
        sums={}
        covered=0
        fallback=SimpleNamespace(RANGE_MODEL=Model(),fish_lookup=lambda name:False)
        def key(self,o):return 'empty'
        def act(self,o):return 'fold'
    s=dict(hand_id='h',actor_seat=2,dealer_seat=5,big_blind=20,pot=30,board=[],
           seats=[dict(seat=i,name='hero' if i==2 else str(i),in_hand=True,folded=False,
                       stack=1990 if i==0 else 1980 if i==1 else 2000,
                       bet=10 if i==0 else 20 if i==1 else 0) for i in range(6)],
           hero=dict(seat=2,hole_cards=['Ah','Kd'],turn_token='offline',valid_actions=[{'action':'fold'},{'action':'call','amount':20}]))
    answer=decision(s,Policy())
    assert answer['action']=='fold'
    assert decision.last['size_aware_ranges']['strength']==.35
    assert 'size_aware_ranges' not in answer


def test_cli_rejects_invalid_or_unconfigured_range_overlay_before_loading_checkpoint(tmp_path):
    import subprocess
    import sys
    base=[sys.executable,'-m','scripts.openpoker_client','--checkpoint',str(tmp_path/'does-not-exist.json')]
    for value in ('0','-1','nan','inf','1.1'):
        result=subprocess.run(base+['--size-aware-ranges',value],capture_output=True,text=True)
        assert result.returncode==2
        assert '--size-aware-ranges must be in (0, 1]' in result.stderr
    result=subprocess.run(base+['--size-aware-ranges','.35'],capture_output=True,text=True)
    assert result.returncode==2
    assert '--size-aware-ranges requires --opponent-ranges and --fish-exploit' in result.stderr


def test_river_solver_queries_must_not_tilt_unbound_hero_range():
    from poker.opponent_ranges import ProfileRangeModel
    o=replace(spot(),street=3,board=('2c','8d','Kh','4s','9c'),
              history=((5,5,1,40,20,0),))
    board=tuple(CARD_ID[c] for c in o.board)
    base=ProfileRangeModel(lambda name:None);base.bind({2:'villain'})
    model=SizeAwareRangeModel(base,.35,nonfish_only=True)
    # The real calibrated river solver requests both ranges with only public
    # board cards removed. Hero is deliberately absent from bound opponents.
    before=base.ranges(o,board,board,(2,5))
    after=model.ranges(o,board,board,(2,5))
    assert after[1]==before[1], 'Opponent overlay changed the unbound hero range'


def test_stale_classifier_preserves_ranges_and_original_name_bindings():
    from scripts.openpoker_client import opponent_profiles
    from poker.opponent_ranges import ProfileRangeModel
    base=ProfileRangeModel(lambda name:None)
    model=SizeAwareRangeModel(base,.35,nonfish_only=True)
    fb=SimpleNamespace(RANGE_MODEL=model,fish_lookup=lambda name:False,
                       range_classification_ready=lambda:False)
    seats=[{'name':'a','folded':False},{'name':'hero','folded':False},
           {'name':'b','folded':False},{'name':'folded','folded':True}]
    opponent_profiles(fb,seats,pad=2,position=1)
    assert base.positions=={0:'a',4:'b'}
    assert model.fish_seats=={0,4} and not model.classification_ready
    o=replace(spot(),position=1,player=1,street=1,board=('2c','8d','Kh'),history=((4,4,1,40,20,0),))
    board=tuple(CARD_ID[c] for c in o.board)
    assert model.ranges(o,board,board,(4,))==base.ranges(o,board,board,(4,))
