# Sourced by split.sh / acc.sh / chain*.sh with C set: refuse a card the fleet has blocked as faulted.
# 11-13: chain6 ran 70 min on qb2 chip 3 under a live cardblock (hung at device open, rc 124 twice).
case $(hostname) in *quietbox2) _h=qb2;; *quietbox) _h=qb1;; *) _h=$(hostname -s);; esac
if [ -e "$HOME/.coworker/state/cardblock-$_h-$C" ]; then
  echo "card $C refused: $HOME/.coworker/state/cardblock-$_h-$C $(date -u +%FT%TZ)"; exit 75
fi
