from uuid import UUID
from home.models import LocalFSDatastores, MongoDBDatastores
from neurobazaar.services.datastorage.abstract_datastore import AbstractDatastore
from neurobazaar.services.datastorage.localfs_datastore import LocalFSDatastore
from neurobazaar.services.datastorage.mongodb_datastore import MongoDBDatastore
import threading
import logging

datastore_manager = None

def getDataStoreManager():
    global datastore_manager
    if datastore_manager is None:
        datastore_manager = DatastoreManager()
        datastore_manager.refresh()
    return datastore_manager

def synchronized(func):
    lock = threading.Lock()
    def wrapper(*args, **kwargs):
        with lock:
            return func(*args, **kwargs)
    
    return wrapper

class DatastoreManager:
    def __init__(self):
        self._datastores = {}
    
    @synchronized
    def refresh(self):
        logging.info("Refreshing datastores...")
        self.refreshLocalFSDatastores()
        self.refreshMongoDBDatastores()
        logging.debug(f"Datastores after refresh: {self._datastores}")
    
    def refreshLocalFSDatastores(self):
        records = {record.UUID: record for record in LocalFSDatastores.objects.all()}
        logging.debug(f"LocalFSDatastores records: {records}")
        
        # Create objects that exist in the model but not in the runtime
        for datastoreUUID, record in records.items():
            if datastoreUUID not in self._datastores:
                try:
                    self.addLocalFSDatastore(datastoreUUID, record.Directory_Path)
                except OSError as e:
                    logging.error(f"Datastore {datastoreUUID} is unavailable: {e}")
    
    def refreshMongoDBDatastores(self):
        records = {record.UUID: record for record in MongoDBDatastores.objects.all()}
        
        # Create objects that exist in the model but not in the runtime
        for datastoreUUID, record in records.items():
            if datastoreUUID not in self._datastores:
                try:
                    self.addMongoDBDatastore(datastoreUUID,
                                             record.Username,
                                             record.Password,
                                             record.Host,
                                             record.Port,
                                             record.Database)
                except ConnectionError as e:
                    logging.error(f"Datastore {datastoreUUID} is unavailable: {e}")
        
    def addLocalFSDatastore(self, datastoreUUID: UUID, storeDirPath: str):
        logging.info(f"\n\nAdding datastore with UUID: {datastoreUUID}")
        datastore = LocalFSDatastore(storeDirPath)
        self._datastores[datastoreUUID] = datastore
        logging.debug(f"Current datastores: {self._datastores}\n\n")
        
    def addMongoDBDatastore(self,
                            datastoreUUID: UUID,
                            username: str,
                            password: str,
                            host: str,
                            port: str,
                            database: str):
        logging.info(f"Adding MongoDB datastore with UUID: {datastoreUUID}")
        datastore = MongoDBDatastore(username, password, host, port, database)
        self._datastores[datastoreUUID] = datastore
        logging.debug(f"MongoDB datastore added: {datastoreUUID}")
    
    def getDatastoreUUIDs(self) -> list:
        return list(self._datastores)

    def getDatastore(self, dataStoreUUID : str) -> AbstractDatastore:
        uuid_obj = UUID(dataStoreUUID)
        if uuid_obj in self._datastores:
            return self._datastores[uuid_obj]
        else:
            self.refresh()
            return self._datastores.get(uuid_obj, None)
        
    def removeDataStore(self, datastoreUUID: str):
        uuid_obj = UUID(datastoreUUID)
        if uuid_obj in self._datastores:
            del self._datastores[uuid_obj]
            logging.info(f"Datastore with UUID: {datastoreUUID} removed")
        else:
            logging.warning(f"Datastore with UUID: {datastoreUUID} not found")
        logging.debug(f"Current datastores: {self._datastores}")