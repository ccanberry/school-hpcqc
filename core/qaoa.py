# core/qaoa.py
import pennylane as qml
from pennylane import numpy as np
import numpy as onp  # Use original numpy only for non-differentiable operations
import jax
import jax.numpy as jnp
import optax
import time

def run_qaoa(cost_H, mixer_H, var_index,
             p: int,
             lr: float,
             epochs: int,
             optimizer_name: str,
             init_method: str,
             gradient_method: str,
             use_jax: bool,
             use_optax: bool,
             warm_start: list = None,
             solution_parser=None,
             device_name: str = "auto",
             n_snapshots: int = 0,
             param_init_method: str = "random",
             param_init_values: dict = None):
    """
    Run a p-layer QAOA and return (params, best_energy, cost_history, epoch_times, best_bitstring, quantum_states).
    
    Args:
        n_snapshots: Number of quantum state snapshots to capture during optimization
        device_name: Device to use ("auto", "lightning.gpu", "lightning.qubit", "default.qubit")
                    "auto" will try lightning.gpu -> lightning.qubit -> default.qubit
        param_init_method: Method to initialize QAOA parameters ("conventional", "random", "heuristic")
        param_init_values: Dictionary with gamma and beta values for heuristic initialization
    """
    # infer sizes
    n_qubits = len(var_index)
    
    # Validate acceleration settings
    if use_optax and not use_jax:
        raise ValueError("use_optax=True requires use_jax=True")
    
    # build initial basis state based on initialization method
    if init_method.lower() == "warm_start" and warm_start is not None:
        init_state = np.array(warm_start, dtype=int)
        print(f"WARM START: Using initial state {warm_start}")
        if solution_parser:
            warm_solution = solution_parser(''.join(map(str, warm_start)))
            print(f"WARM START Solution: {warm_solution}")
    elif init_method.lower() == "uniform":
        # Uniform superposition - no basis state preparation needed
        init_state = None
        print(f"UNIFORM START: Starting in |+> superposition")
    elif init_method.lower() == "random":
        # Random computational basis state
        init_state = np.random.choice([0, 1], size=n_qubits)
        print(f"RANDOM START: Using random state {init_state.tolist()}")
        if solution_parser:
            random_solution = solution_parser(''.join(map(str, init_state)))
            print(f"RANDOM START Solution: {random_solution}")
    else:
        raise ValueError(f"Unknown initialization method: {init_method}")

    # map gradient_method → PennyLane diff_method
    gm = gradient_method.lower()
    if gm == "parameter_shift":
        diff_method = "parameter-shift"
    elif gm == "finite_diff":
        diff_method = "finite-diff"
    elif gm == "adjoint":
        diff_method = "adjoint"
    else:
        raise ValueError(f"Unknown gradient_method: {gradient_method}")

    # choose interface and device based on acceleration settings
    # Device selection logic
    if device_name == "auto":
        # Try to use GPU device regardless of JAX setting for fair speed comparison
        try:
            dev = qml.device("lightning.gpu", wires=n_qubits)
            device_used = "lightning.gpu"
        except Exception as e:
            print(f"GPU device not available ({e}), trying lightning.qubit")
            try:
                dev = qml.device("lightning.qubit", wires=n_qubits)
                device_used = "lightning.qubit"
            except Exception as e2:
                print(f"Lightning device not available ({e2}), using default.qubit")
                dev = qml.device("default.qubit", wires=n_qubits)
                device_used = "default.qubit"
    else:
        # Use specific device
        try:
            dev = qml.device(device_name, wires=n_qubits)
            device_used = device_name
        except Exception as e:
            print(f"Requested device '{device_name}' not available ({e}), falling back to default.qubit")
            dev = qml.device("default.qubit", wires=n_qubits)
            device_used = "default.qubit"
    
    # Set interface
    if use_jax:
        interface = "jax"
        print(f"Using JAX interface with {device_used}")
    else:
        interface = "autograd"
        print(f"Using PennyLane autograd interface with {device_used}")
        
    # Validate device compatibility
    if device_used == "lightning.gpu" and not use_jax:
        print("WARNING: lightning.gpu works best with JAX interface for optimal performance")

    # define a single QAOA layer
    def qaoa_layer(gamma, beta):
        qml.qaoa.cost_layer(gamma, cost_H)
        qml.qaoa.mixer_layer(beta, mixer_H)

    # cost QNode
    @qml.qnode(dev, interface=interface, diff_method=diff_method)
    def cost_qnode(params):
        gammas, betas = params[0], params[1]
        
        # Initialize quantum state based on init_method
        if init_state is not None:
            # Warm start or random: prepare specific computational basis state
            qml.BasisState(init_state, wires=range(n_qubits))
        else:
            # Uniform: prepare equal superposition |+⟩^⊗n
            for i in range(n_qubits):
                qml.Hadamard(wires=i)
        
        # Apply QAOA layers
        qml.layer(qaoa_layer, p, gammas, betas)
        return qml.expval(cost_H)

    # State QNode - to extract the quantum state for best solution
    @qml.qnode(dev, interface=interface)
    def state_qnode(params):
        gammas, betas = params[0], params[1]
        
        # Initialize quantum state based on init_method
        if init_state is not None:
            # Warm start or random: prepare specific computational basis state
            qml.BasisState(init_state, wires=range(n_qubits))
        else:
            # Uniform: prepare equal superposition |+⟩^⊗n
            for i in range(n_qubits):
                qml.Hadamard(wires=i)
        
        # Apply QAOA layers
        qml.layer(qaoa_layer, p, gammas, betas)
        return qml.state()

    # Initialize QAOA parameters based on initialization method
    if param_init_method.lower() == "random":
        print(f"QAOA PARAMETERS: Using random initialization (0, π)")
        qaoa_params = np.array([
            np.random.uniform(0, np.pi, p),  # gamma parameters
            np.random.uniform(0, np.pi, p)   # beta parameters
        ], requires_grad=True)
    elif param_init_method.lower() == "heuristic":
        if param_init_values is None:
            raise ValueError("param_init_values must be provided for heuristic initialization")
        print(f"QAOA PARAMETERS: Using heuristic initialization from config")
        
        # Get gamma and beta values from config
        gamma_values = [param_init_values.get('gamma', 1)] * p
        beta_values = [param_init_values.get('beta', 1)] * p
        qaoa_params = np.array([gamma_values, beta_values], requires_grad=True)
    else:
        raise ValueError(f"Unknown parameter initialization method: {param_init_method}")
    print(f"Initial gamma={qaoa_params[0]}, beta={qaoa_params[1][0]}")

    cost_history = []
    epoch_times = []  # Track time for each epoch
    quantum_states = []  # Track quantum states at intervals
    best_cost = float('inf')  # Track the best cost encountered
    best_epoch = 0  # Track when the best cost was found
    best_params = None  # Track the parameters that gave the best cost

    # Determine epochs at which to capture quantum states
    if n_snapshots > epochs:
        n_snapshots = epochs
    snapshot_epochs = []
    if n_snapshots > 0:
        interval = max(1, epochs // n_snapshots)
        snapshot_epochs = list(range(0, epochs, interval))
        if (epochs - 1) not in snapshot_epochs:
            snapshot_epochs.append(epochs - 1)  # Always include the final epoch
    
    #print(f"Will capture quantum states at epochs: {snapshot_epochs}")

    # Add helper function for initial state preparation (reusable)
    def prepare_initial_state():
        if init_state is not None:
            qml.BasisState(init_state, wires=range(n_qubits))
        else:
            for i in range(n_qubits):
                qml.Hadamard(wires=i)

    # Add helper function to get initial state vector
    @qml.qnode(dev, interface=interface)
    def get_initial_state():
        prepare_initial_state()
        return qml.state()

    # Add helper function to measure state
    @qml.qnode(dev, interface=interface)
    def get_state():
        gammas, betas = qaoa_params[0], qaoa_params[1]
        prepare_initial_state()
        qml.layer(qaoa_layer, p, gammas, betas)
        return qml.state()

    # Add initial cost evaluation before optimization starts
    @qml.qnode(dev, interface=interface)
    def eval_initial_cost():
        prepare_initial_state()
        return qml.expval(cost_H)
    
    initial_cost = eval_initial_cost()
    print(f"INITIAL COST: {initial_cost:.4f}")
    
    # Capture the true initial state (before any optimization)
    #initial_state_vector = get_initial_state()
    #initial_probs = np.abs(initial_state_vector)**2
    #quantum_states.append([round(float(p), 6) for p in initial_probs])
    
    # Initialize best cost tracking
    best_cost = np.inf
    best_epoch = 0
    best_params = qaoa_params.copy()
    
    print("STARTING QAOA OPTIMIZATION...")

    if use_optax:
        # JAX + Optax path
        print("Using Optax optimizer with JAX")
        optimizer = optax.adam(lr)
        opt_state = optimizer.init(qaoa_params)

        # Ensure parameters are JAX arrays
        qaoa_params = jnp.array(qaoa_params) if not isinstance(qaoa_params, jnp.ndarray) else qaoa_params

        @jax.jit
        def step(pms, st):
            loss, grads = jax.value_and_grad(lambda x: cost_qnode(x))(pms)
            updates, st = optimizer.update(grads, st)
            pms = optax.apply_updates(pms, updates)
            return pms, st, loss

        for epoch in range(epochs):
            epoch_start = time.perf_counter()
            qaoa_params, opt_state, loss = step(qaoa_params, opt_state)
            epoch_end = time.perf_counter()
            
            cost_history.append(float(loss))
            epoch_times.append(epoch_end - epoch_start)
            
            # Capture quantum state at snapshot epochs
            if epoch in snapshot_epochs:
                state = state_qnode(qaoa_params)
                probs = np.abs(state)**2
                quantum_states.append([round(float(p), 6) for p in probs])
            
            # Track best cost
            if loss < best_cost:
                best_cost = float(loss)
                best_epoch = epoch+1 if loss < initial_cost else 0
                best_params = qaoa_params.copy()

            if epoch % (epochs/10) == 0:
                print(f"Epoch {epoch+1}/{epochs}, Cost: {loss:.4f}, Best: {best_cost:.4f} (epoch {best_epoch})")

    elif use_jax:
        # JAX interface with PennyLane optimizers (no Optax)
        print("Using JAX interface with PennyLane optimizers")
        name = optimizer_name.lower()
        if name == "adam":
            optim = qml.AdamOptimizer(stepsize=lr)
        elif name in ("sgd", "gradientdescent"):
            optim = qml.GradientDescentOptimizer(stepsize=lr)
        elif name == "spsa":
            optim = qml.SPSAOptimizer(stepsize=lr)
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_name}")

        # Convert to JAX arrays for consistency
        qaoa_params = jnp.array(qaoa_params) if not isinstance(qaoa_params, jnp.ndarray) else qaoa_params

        for epoch in range(epochs):
            epoch_start = time.perf_counter()
            qaoa_params, energy = optim.step_and_cost(cost_qnode, qaoa_params)
            epoch_end = time.perf_counter()
            
            cost_history.append(float(energy))
            epoch_times.append(epoch_end - epoch_start)
            
            # Capture quantum state at snapshot epochs
            if epoch in snapshot_epochs:
                state = state_qnode(qaoa_params)
                probs = np.abs(state)**2
                quantum_states.append([round(float(p), 6) for p in probs])
            
            # Track best cost
            if energy < best_cost:
                best_cost = float(energy)
                best_epoch = epoch
                best_params = qaoa_params.copy()
            
            if epoch % 5 == 0:
                state = get_state()
                best_state = onp.argmax(onp.abs(state)**2)
                
            if epoch % 20 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Cost: {energy:.4f}, Best: {best_cost:.4f} (epoch {best_epoch+1})")

    else:
        # Pure PennyLane path (no JAX, no Optax)
        print("Using pure PennyLane optimizers")
        name = optimizer_name.lower()
        if name == "adam":
            optim = qml.AdamOptimizer(stepsize=lr)
        elif name in ("sgd", "gradientdescent"):
            optim = qml.GradientDescentOptimizer(stepsize=lr)
        elif name == "spsa":
            optim = qml.SPSAOptimizer(stepsize=lr)
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_name}")

        for epoch in range(epochs):
            epoch_start = time.perf_counter()
            qaoa_params, energy = optim.step_and_cost(cost_qnode, qaoa_params)
            epoch_end = time.perf_counter()
            
            cost_history.append(float(energy))
            epoch_times.append(epoch_end - epoch_start)
            
            # Capture quantum state at snapshot epochs
            if epoch in snapshot_epochs:
                state = state_qnode(qaoa_params)
                probs = np.abs(state)**2
                quantum_states.append([round(float(p), 6) for p in probs])
            
            # Track best cost
            if energy < best_cost:
                best_cost = float(energy)
                best_epoch = epoch
                best_params = qaoa_params.copy()
            
            if epoch % 20 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Cost: {energy:.3f}, Best: {best_cost:.3f} (epoch {best_epoch+1})")

    # Print final optimization summary
    print(f"\nQAOA OPTIMIZATION COMPLETE:")
    print(f" Best cost: {best_cost:.4f} (at epoch {best_epoch+1}/{epochs})")
    if best_cost < initial_cost and warm_start is not None:
        improvement = initial_cost - best_cost
        print(f"  Best cost was {improvement:.4f} better than warm start cost")
    else:
        print(f"  No improvement over initial cost {initial_cost:.4f}")

    # Use best parameters for final state
    qaoa_params = best_params

    # Extract the best bitstring from the quantum state
    final_state = state_qnode(best_params)
    probs = np.abs(final_state)**2
    best_bitstring_idx = np.argmax(probs)
    best_bitstring = format(best_bitstring_idx, f'0{n_qubits}b')

    return qaoa_params, best_cost, cost_history, epoch_times, best_bitstring, quantum_states