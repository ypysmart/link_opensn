package module

import (
	"NodeDaemon/model"
	"NodeDaemon/pkg/synchronizer"
	"NodeDaemon/share/key"
	"NodeDaemon/share/signal"
	"math"
	"math/rand"
	"sync"
	"time"

	"github.com/sirupsen/logrus"
)

// RayleighFadingConfig holds parameters for the Rayleigh fading simulation.
//
// Model: at each interval, each connected link independently draws a signal
// amplitude r ~ Rayleigh(Sigma). If r < Threshold the link is disconnected,
// simulating a deep-fade outage.
//
// Disconnection probability per interval:
//
//	P(disconnect) = 1 - exp(-Threshold² / (2 × Sigma²))
//
// Example with Sigma=1.0, Threshold=0.5:
//
//	P ≈ 11.75%  (moderate fading scenario)
type RayleighFadingConfig struct {
	// Sigma is the scale parameter σ of the Rayleigh distribution.
	// Larger σ means stronger average signal (fewer outages).
	Sigma float64

	// Threshold is the minimum acceptable signal amplitude.
	// Links whose sampled amplitude falls below this value are disconnected.
	Threshold float64

	// Interval is how often the fading check is performed.
	Interval time.Duration
}

// rayleighSample draws one sample from Rayleigh(sigma) using the inverse-CDF
// method: r = sigma * sqrt(-2 * ln(U)), where U ~ Uniform(0,1).
func rayleighSample(sigma float64, rng *rand.Rand) float64 {
	u := rng.Float64()
	if u == 0 {
		u = 1e-15 // guard against ln(0)
	}
	return sigma * math.Sqrt(-2*math.Log(u))
}

// applyRayleighFading evaluates every connected link owned by this node.
// "Owned" means EndInfos[0].EndNodeIndex == key.NodeIndex, which prevents
// both endpoints of a cross-machine link from racing to disconnect it.
func applyRayleighFading(cfg RayleighFadingConfig, rng *rand.Rand) {
	links, err := synchronizer.GetLinkList(key.NodeIndex)
	if err != nil {
		logrus.Errorf("RayleighFading: get link list error: %s", err.Error())
		return
	}

	// Fetch runtime parameter map (connect/delay/loss/bw) for this node.
	// This reflects the most-recently written state, overriding the initial
	// parameters embedded in the link object.
	paramMap, err := synchronizer.GetLinkListParameters(key.NodeIndex)
	if err != nil {
		logrus.Warnf("RayleighFading: get link parameters error: %s, falling back to embedded parameters", err.Error())
		paramMap = nil
	}

	for _, l := range links {
		base := l.GetLinkBasePtr()
		linkID := base.GetLinkID()

		// Only the primary node (EndInfos[0]) makes fading decisions to avoid
		// duplicate disconnections for cross-machine links.
		if base.EndInfos[0].EndNodeIndex != key.NodeIndex {
			continue
		}

		// Determine whether the link is currently connected, preferring the
		// runtime parameter key over the embedded snapshot.
		connected := false
		if paramMap != nil {
			if p, ok := paramMap[linkID]; ok {
				connected = p[model.ConnectParameter] != 0
			} else {
				connected = base.IsConnected()
			}
		} else {
			connected = base.IsConnected()
		}

		if !connected {
			continue // link already down, nothing to do
		}

		amplitude := rayleighSample(cfg.Sigma, rng)
		if amplitude >= cfg.Threshold {
			// Signal is strong enough – link remains up.
			continue
		}

		logrus.Infof(
			"RayleighFading: link %s sampled amplitude=%.4f < threshold=%.4f → disconnecting",
			linkID, amplitude, cfg.Threshold,
		)

		// For cross-machine links, both nodes' parameter keys must be updated
		// so their respective LinkParameterModules call Disconnect() locally.
		nodesToUpdate := []int{base.EndInfos[0].EndNodeIndex}
		if base.CrossMachine {
			nodesToUpdate = append(nodesToUpdate, base.EndInfos[1].EndNodeIndex)
		}

		for _, nodeIdx := range nodesToUpdate {
			param, err := synchronizer.GetLinkParameter(nodeIdx, linkID)
			if err != nil {
				// Parameter key may not exist yet; initialise from the embedded map.
				param = make(map[string]int64)
				for k, v := range base.GetLinkBasePtr().Parameter {
					param[k] = v
				}
			}
			param[model.ConnectParameter] = 0
			if err := synchronizer.UpdateLinkParameter(nodeIdx, linkID, param); err != nil {
				logrus.Errorf(
					"RayleighFading: update connect param of link %s on node %d error: %s",
					linkID, nodeIdx, err.Error(),
				)
			}
		}
	}
}

// rayleighFadingDaemonFunc returns the daemon goroutine body for this module.
func rayleighFadingDaemonFunc(cfg RayleighFadingConfig) func(sigChan chan int, errChan chan error) {
	return func(sigChan chan int, errChan chan error) {
		// Use a module-local RNG so concurrent modules don't share state.
		rng := rand.New(rand.NewSource(time.Now().UnixNano()))
		ticker := time.NewTicker(cfg.Interval)
		defer ticker.Stop()

		logrus.Infof(
			"RayleighFading: started (sigma=%.4f, threshold=%.4f, interval=%s)",
			cfg.Sigma, cfg.Threshold, cfg.Interval,
		)

		for {
			select {
			case sig := <-sigChan:
				if sig == signal.STOP_SIGNAL {
					logrus.Info("RayleighFading: stopping")
					return
				}
			case <-ticker.C:
				applyRayleighFading(cfg, rng)
			}
		}
	}
}

// RayleighFadingModule periodically applies Rayleigh-distributed fading to
// all connected links managed by this node.
type RayleighFadingModule struct {
	Base
}

// CreateRayleighFadingModule constructs a RayleighFadingModule with the given
// configuration. Call module.Run() to start it.
func CreateRayleighFadingModule(cfg RayleighFadingConfig) *RayleighFadingModule {
	return &RayleighFadingModule{
		Base: Base{
			sigChan:    make(chan int),
			errChan:    make(chan error),
			running:    false,
			daemonFunc: rayleighFadingDaemonFunc(cfg),
			wg:         new(sync.WaitGroup),
			ModuleName: "Rayleigh Fading Module",
		},
	}
}
