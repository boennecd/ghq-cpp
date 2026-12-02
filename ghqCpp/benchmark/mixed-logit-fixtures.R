eta <- matrix(data = c(-0.231792563572526, 0.539682839997113, -0.00460151582956314, 0.435237016528845, 0.983812189660966, -0.239929641131312, 0.554890442639589, 0.869410462211818, -0.575714957434684, 0.303347532171756, -0.748889808077365, -0.465558662544936), nrow = 3)
Sigma <- matrix(data = c(1.07173376588632, 0.760530258851724, -0.920427236518008, 0.760530258851724, 3.4214999078618, -1.56325086522103, -0.920427236518008, -1.56325086522103, 2.44510218991128), nrow = 3)
which_cat <- 1:4 - 1L
fixture <- list(eta = eta, Sigma = Sigma, categories = which_cat)
# Add two weak random effects to the same four observed outcomes.
wide <- list(eta = rbind(eta, -1.5, -2), Sigma = diag(x = c(1, 1, 1, .2, .15)),
             categories = which_cat)
wide$Sigma[1:3, 1:3] <- Sigma
cases <- list(original = fixture, five_dimensional = wide)
