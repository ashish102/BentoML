import logging, bentoml

l = logging.getLogger("bentoml")
print("Logger:", l)
print("Level:", logging.getLevelName(l.level))
print("Handlers:", l.handlers)
print("Propagate:", l.propagate)

# See all active named loggers
print("Known loggers:", list(logging.Logger.manager.loggerDict.keys())[:40])