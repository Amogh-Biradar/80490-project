"""Positive sliding of a horizontally constrained point mass, in SI units."""

import numpy as np


def integrate(position, velocity, delta_velocity, dt):
    """Semi-implicit Euler, shared by the simulator and every predictor."""
    next_velocity = velocity + delta_velocity
    return position + dt * next_velocity, next_velocity


def accelerations(velocity, force, mass, friction, cfg):
    """Drive and opposing acceleration magnitudes for the simulated surface."""
    if not np.all(np.isfinite([velocity, force, mass, friction])):
        raise ValueError("Simulation inputs must be finite")
    if np.any(velocity <= 0) or np.any(mass <= 0) or np.any(friction < 0):
        raise ValueError("Expected forward sliding, positive mass and nonnegative friction")
    strengthening = 1 + cfg["strength"] * velocity / (cfg["speed_scale"] + velocity)
    return force / mass, friction * cfg["gravity"] * strengthening


def simulate(initial_position, initial_velocity, force, mass, friction, cfg, engine="numerical"):
    """Simulate a batch of trajectories sharing a horizon."""
    fields = [np.asarray(value, dtype=np.float64) for value in
              (initial_position, initial_velocity, force, mass, friction)]
    x0, v0, force, mass, friction = fields
    if (force.ndim != 2 or force.shape[1] != cfg["steps"]
            or any(value.shape != (len(force),) for value in (x0, v0, mass, friction))):
        raise ValueError("Expected one initial state and physical setting per force schedule")
    if not np.isfinite(x0).all() or cfg["dt"] <= 0:
        raise ValueError("Expected finite positions and a positive timestep")
    position = np.column_stack([x0, np.zeros_like(force)])
    velocity = np.column_stack([v0, np.zeros_like(force)])
    dt = cfg["dt"]
    if engine == "pybullet":
        return simulate_bullet(position, velocity, force, mass, friction, cfg)
    if engine != "numerical":
        raise ValueError(f"Unknown simulator: {engine}")
    for step, command in enumerate(force.T):
        drive, opposition = accelerations(velocity[:, step], command, mass, friction, cfg)
        position[:, step + 1], velocity[:, step + 1] = integrate(
            position[:, step], velocity[:, step], dt * (drive - opposition), dt
        )
        if np.any(velocity[:, step + 1] <= 0):
            raise ValueError("Trajectory exited the positive sliding regime")
    return position, velocity


def simulate_bullet(position, velocity, force, mass, friction, cfg):
    """Use DIRECT-mode rigid-body integration with an explicit sliding contact law."""
    import pybullet as bullet

    client = bullet.connect(bullet.DIRECT)
    if client < 0:
        raise RuntimeError("PyBullet DIRECT connection failed")
    try:
        bullet.setTimeStep(cfg["dt"], physicsClientId=client)
        bullet.setGravity(0, 0, 0, physicsClientId=client)
        # Each collision-free point mass is constrained to horizontal motion by
        # construction. The ideal surface's normal support and friction are explicit.
        bodies = []
        for x0, v0, body_mass in zip(position[:, 0], velocity[:, 0], mass):
            body = bullet.createMultiBody(float(body_mass), basePosition=[x0, 0, 0],
                                          physicsClientId=client)
            bullet.changeDynamics(body, -1, linearDamping=0, angularDamping=0,
                                  physicsClientId=client)
            bullet.resetBaseVelocity(body, [v0, 0, 0], physicsClientId=client)
            bodies.append(body)
        for step, command in enumerate(force.T):
            _, opposition = accelerations(velocity[:, step], command, mass, friction, cfg)
            for body, net_force, x in zip(bodies, command - mass * opposition, position[:, step]):
                bullet.applyExternalForce(body, -1, [net_force, 0, 0], [x, 0, 0],
                                          bullet.WORLD_FRAME, physicsClientId=client)
            bullet.stepSimulation(physicsClientId=client)
            for index, body in enumerate(bodies):
                position[index, step + 1] = bullet.getBasePositionAndOrientation(
                    body, physicsClientId=client)[0][0]
                velocity[index, step + 1] = bullet.getBaseVelocity(body, physicsClientId=client)[0][0]
            if np.any(velocity[:, step + 1] <= 0):
                raise ValueError("Trajectory exited the positive sliding regime")
        return position, velocity
    finally:
        bullet.disconnect(client)
