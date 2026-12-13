# Sourced by split.sh / acc.sh / chain*.sh with C set: refuse a card the fleet has blocked as faulted.
# 11-13: chain6 ran 70 min on qb2 chip 3 under a live cardblock (hung at device open, rc 124 twice).
case $(hostname) in *quietbox2) _h=qb2;; *quietbox) _h=qb1;; *) _h=$(hostname -s);; esac
if [ -e "$HOME/.coworker/state/cardblock-$_h-$C" ]; then
  echo "card $C refused: $HOME/.coworker/state/cardblock-$_h-$C $(date -u +%FT%TZ)"; exit 75
fi
# The card flock is this host's own (qb2: spd_qb2_chipN.lock). 11-13: a glob over spd_*_ picked a stray
# spd_qb1_card1.lock on qb2, so ab5 and the probe held a lock nobody else takes.
[ "$_h" = qb2 ] && _u=chip || _u=card
cardlock() { readlink -f "$HOME/spd_${_h}_${_u}$1.lock"; }
